"""GSEA prerank on a full DE ranking, with bar, dot, enrichment, ridge, network and leading-edge views."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import codegen, history, ui
from labseq import plots as P
from labseq import static_plots as S
from labseq.analysis import heatmap as H
from labseq.analysis import terms as T
from labseq.analysis.enrichment import gsea_prerank
from labseq.analysis.genelists import match_genes
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.enrich_ora import fold_changes, gene_key, words

SECTION = "Gene sets & pathways"
GSEA_PLOTS = ["Bar plot (NES)", "Dot plot", "Enrichment plot", "Ridge plot", "Enrichment map (network)",
              "Leading-edge heatmap", "Leading-edge overlap", "Genes in terms (heatmap)", "Compare comparisons (NES)"]


class EnrichGSEA(Module):
    def render(self, ws: Workspace) -> None:
        st.title("GSEA")
        st.write("Gene set enrichment on all tested genes, ranked by sign(log2FC) × −log10(p). "
                 "No cut-off needed: it finds pathways that shift up or down as a whole.")
        if not ui.needs(ws, self):
            return
        res = ui.pick_result(ws, "de", "Comparison", "gsea_de")
        self.body(ws, res)

    def body(self, ws: Workspace, res, p: str = "gsea", kind: str = "gsea", names: pd.Series | None = None, organism: str = "") -> None:
        """Everything below the choice of the comparison. The single-cell page uses it too, with its own widget keys (``p``) and result
        store (``kind``); ``names``: the gene names of its file."""
        picked = ui.gene_set_picker(p, ws, names, organism)
        if picked is None:
            return
        lib, sets = picked
        c = st.columns(3)
        perms = c[0].select_slider("Permutations", [100, 250, 500, 1000, 2000], 1000, key=f"{p}_perm")
        min_size = c[1].number_input("Smallest set", 5, 500, 15, key=f"{p}_min")
        max_size = c[2].number_input("Largest set", 50, 5000, 500, key=f"{p}_max")
        name = f"{res.name} · {lib}"
        if st.button("Run GSEA", type="primary", icon=":material/play_arrow:", key=f"{p}_run"):
            ranking = res.ranking(by=gene_key(res, sets))
            ws.put(kind, name, ui.long_task("Running GSEA", gsea_prerank, ranking, sets, lib, name, int(perms),
                                              int(min_size), int(max_size), estimate=max(10, len(sets) * perms / 4e4)),
                   settings={"comparison": res.name, "gene set library": lib, "gene sets in library": len(sets),
                             "permutations": int(perms), "smallest set": int(min_size), "largest set": int(max_size),
                             "ranking": "sign(log2FC) × −log10(p)", "genes ranked": int(len(ranking)), "seed": 42})
            st.rerun()

        r = ws.store(kind).get(name)
        if r is None:
            return
        for line in r.log:
            st.caption(line)
        if r.table.empty:
            return
        t = r.table
        ui.analysis_code(f"{p}_{ui.slug(name)}", lambda: codegen.gsea(
            name, res.ranking(by=gene_key(res, sets)), sets, history.last_params(ws, kind, name)))
        k = ui.slug(name)
        c = st.columns([1, 3], vertical_alignment="center")
        cut = float(c[0].selectbox("FDR below", [0.01, 0.05, 0.1, 0.25], 1, key=f"{p}_fdr_{k}",
                                   help="0.25 was the usual cut-off for GSEA that shuffles samples. Here the genes "
                                        "are shuffled, which needs a stricter one."))
        sig = t[t["fdr"] < cut]
        c[1].write(f"**{len(sig)}** gene sets with FDR < {cut:g} ({int((sig['NES'] > 0).sum())} up, "
                   f"{int((sig['NES'] < 0).sum())} down in {res.settings.target}).")
        c[1].caption("Genes of a set that always move together (ribosome, cell cycle, histones) can still pass by "
                     "chance: with no real effect about 1 in 12 such sets had FDR < 0.05 in our simulation. Check the "
                     "leading-edge heatmap before you build on one set.")
        c = st.columns([2, 1, 1])
        plot = c[0].selectbox("Plot", GSEA_PLOTS, key=f"{p}_plot_{k}")
        top = c[1].number_input("Terms (per direction)", 2, 40, 10, key=f"{p}_top_{k}")
        simplify = c[2].toggle("Merge similar terms", False, key=f"{p}_simp_{k}",
                               help="Merge terms whose leading-edge genes overlap a lot; keeps the most significant.")
        tt = t
        if simplify:
            tt = T.simplify(t[t["fdr"] < 1].head(300), 0.4, pcol="fdr")
            st.caption(f"Terms merged into {len(tt)} groups of similar terms.")
        tk = f"{p}_tbl_{k}"
        picks = ui.table_picks(tk)
        if picks and plot != "Enrichment plot" and st.session_state.get(f"{tk}_show", True):
            st.caption("Terms you clicked in the table are drawn as enrichment plots below the main plot.")
        self._plot(ws, res, r, tt, plot, int(top), name, k, sets, cut, p, kind)
        if picks:
            avail = [x for x in picks if x in r.curves][:8]
            if avail and plot != "Enrichment plot":
                tti = r.table.set_index("term")
                stats = {x: (float(tti.loc[x, "NES"]), float(tti.loc[x, "fdr"])) for x in avail}
                curves = {x: r.curves[x] for x in avail}
                n = len(r.ranking)
                ui.figure(ws, f"{p}_pick_{k}_{ui.slug('_'.join(avail))[:40]}",
                          P.gsea_curves(curves, n, stats, r.ranking), lambda: S.gsea_curves(curves, n, stats, r.ranking),
                          section=SECTION, title=f"GSEA: {', '.join(avail)[:80]}",
                          **words(kind, "All tested genes are sorted from higher to lower. The line climbs at every gene of the set (small ticks) and falls in between: a "
                                "peak at the left means the set is up as a whole, a valley at the right that it is down."))
            ui.term_genes_editor(ws, f"{p}_te_{k}", [x for x in picks if x in sets], sets, res.table["gene_name"])
        tbl = t.set_index("term")
        cols = [c for c in ("NES", "fdr", "pvalue", "size", "tag_pct", "leading_edge") if c in tbl.columns]
        ui.gene_table(tbl[cols], tk, title="Gene sets (click to draw them and see their genes)",
                      search_cols=("leading_edge",), height=300, what="gene sets or genes",
                      show_label="Draw the gene sets I click", download_name=f"GSEA {name}",
                      column_config={"NES": st.column_config.NumberColumn(format="%.2f"),
                                     "fdr": st.column_config.NumberColumn(format="%.3f"),
                                     "pvalue": st.column_config.NumberColumn(format="%.3f")})

    def _plot(self, ws, res, r, t, plot, top, name, k, sets, cut, p, kind) -> None:
        if plot.startswith("Bar"):
            ui.figure(ws, f"{p}_{k}", P.gsea_bar(t, top, name, fdr=cut),
                      lambda: S.gsea_bar(t, top, name, fdr=cut),
                      section=SECTION, title=f"GSEA: {name}",
                      **words(kind, f"One bar per gene set. To the right: the set is higher in {res.settings.target} as a whole, to the left: lower. The length is the "
                                    "strength, comparable between sets of different size. Pale bars are not significant."))
        elif plot == "Dot plot":
            ui.figure(ws, f"{p}_dot_{k}", P.gsea_dotplot(t, top, name), lambda: S.gsea_dotplot(t, top, name),
                      section=SECTION, title=f"GSEA dot plot: {name}",
                      **words(kind, f"One dot per gene set. To the right: higher in {res.settings.target} as a whole, to the left: lower. The bigger the dot, the more genes "
                                    "drive it (leading edge); the colour shows how clear it is (FDR).", "Dot size = leading-edge genes; colour = FDR."))
        elif plot == "Enrichment plot":
            avail = [x for x in t["term"] if x in r.curves]
            terms = st.multiselect("Gene sets (several are overlaid)", avail, default=avail[:1],
                                   max_selections=8, key=f"{p}_terms_{k}")
            rank = st.toggle("Show ranked metric", True, key=f"{p}_rank_{k}")
            if not terms:
                return
            curves = {x: r.curves[x] for x in terms}
            tt = r.table.set_index("term")
            stats = {x: (float(tt.loc[x, "NES"]), float(tt.loc[x, "fdr"])) for x in terms}
            ranking = r.ranking if rank else None
            n = len(r.ranking)
            ui.figure(ws, f"{p}_curve_{k}_{ui.slug('_'.join(terms))[:50]}",
                      P.gsea_curves(curves, n, stats, ranking), lambda: S.gsea_curves(curves, n, stats, ranking),
                      section=SECTION, title=f"GSEA: {', '.join(terms)[:80]}",
                      **words(kind, "All tested genes are sorted from higher to lower. The line climbs at every gene of the set (small ticks) and falls in between: a "
                                "peak at the left means the set is up as a whole, a valley at the right that it is down."))
        elif plot.startswith("Ridge"):
            c = st.columns(2)
            what = c[0].segmented_control("Values", ["log2 fold change", "Ranking metric"],
                                          default="log2 fold change", key=f"{p}_ridge_v_{k}") or "log2 fold change"
            which = c[1].segmented_control("Genes", ["Leading edge", "Whole gene set"], default="Leading edge",
                                           key=f"{p}_ridge_g_{k}") or "Leading edge"
            vals = fold_changes(res, gene_key(res, sets)) if what.startswith("log2") else r.ranking
            core = which == "Leading edge"
            xl = f"{'log2 fold change' if what.startswith('log2') else 'Ranking metric'} of " \
                 f"{'leading-edge genes' if core else 'all genes in the set'}"
            ui.figure(ws, f"{p}_ridge_{k}", P.gsea_ridge(t, vals, top, core_only=core, sets=sets, xlabel=xl),
                      lambda: S.gsea_ridge(t, vals, top, core_only=core, sets=sets, xlabel=xl),
                      section=SECTION, title=f"GSEA ridge plot: {name}",
                      **words(kind, *["Distribution of the fold changes (or ranking metric) of each gene set's genes: a "
                                      "set shifted to the right goes up as a whole."] * 2))
        elif plot == "Leading-edge overlap":
            sig = t.sort_values("fdr").head(max(top * 2, 4))
            genes = T.term_genes(sig)
            if len(genes) < 2:
                st.info("Fewer than two gene sets have leading-edge genes, so there is nothing to compare. Pick more gene sets.")
                return
            sim = T.similarity(genes)
            lab = sim.rename(index=lambda x: P._short(x, 50), columns=lambda x: P._short(x, 50))
            shared = pd.DataFrame([[len(genes[a] & genes[b]) for b in sim.columns] for a in sim.index],
                                  index=lab.index, columns=lab.columns).astype(str)
            ui.figure(ws, f"{p}_leov_{k}", P.module_heatmap(lab, "Leading-edge overlap", False, "Jaccard<br>(colour)",
                                                              text=shared, cluster_rows=True, cluster_cols=True),
                      lambda: S.module_heatmap(lab, "Leading-edge overlap", False, "Jaccard", text=shared,
                                               cluster_rows=True, cluster_cols=True),
                      section=SECTION, title=f"Leading-edge overlap: {name}",
                      **words(kind, *["How much the leading edges (core genes) of the top gene sets overlap. Colour: "
                                      "Jaccard index (0-1); numbers in the cells: shared genes. Sets driven by the same "
                                      "genes form blocks."] * 2))
        elif plot.startswith("Compare"):
            lib = name.split(" · ", 1)[1] if " · " in name else ""
            others = {n.split(" · ")[0]: x.table for n, x in ws.store(kind).items()
                      if n.endswith(f" · {lib}") and not x.table.empty}
            if len(others) < 2:
                st.info(f"Run GSEA with the same gene sets ({lib}) on at least one more comparison to compare "
                        "them here.", icon=":material/info:")
                return
            pick = st.multiselect("Comparisons", list(others), default=list(others)[:6], key=f"{p}_cmp_{k}")
            tabs_ = {p_: others[p_] for p_ in pick}
            if len(tabs_) >= 1:
                ui.figure(ws, f"{p}_cmp_{k}_{len(tabs_)}", P.nes_compare(tabs_, top, fdr=cut),
                          lambda: S.nes_compare(tabs_, top, fdr=cut), section=SECTION, title=f"NES across comparisons: {lib}",
                          **words(kind, *["Gene sets among the top up / down of any chosen comparison. Colour: NES; size: -log10 FDR."] * 2))
        elif plot.startswith("Enrichment map"):
            thr = st.slider("Link terms sharing at least (Jaccard)", 0.05, 0.8, 0.2, 0.05, key=f"{p}_thr_{k}")
            sig = t[t["fdr"] < cut].sort_values("fdr").head(top * 3)
            if len(sig) < 2:
                st.info(f"Fewer than two gene sets with FDR < {cut:g}: nothing to connect. Raise the cut-off above.")
                return
            sim = T.similarity(T.term_genes(sig))
            pos = T.spring_layout(sim, threshold=thr)
            import numpy as _np

            off = sim.to_numpy().copy()
            _np.fill_diagonal(off, 0)
            if not (off >= thr).any():
                st.info(f"No two of these gene sets share enough leading-edge genes (Jaccard ≥ {thr:g}) to be "
                        f"linked; the largest overlap is {off.max():.2f}. Lower the slider to see links.",
                        icon=":material/link_off:")
            ui.figure(ws, f"{p}_emap_{k}", P.term_network(sig, sim, pos, thr, "NES", name),
                      lambda: S.term_network(sig, sim, pos, thr, "NES", name), section=SECTION,
                      title=f"GSEA enrichment map: {name}",
                      **words(kind, *["Colour = NES (up red, down blue with the default colours); size = gene set size; "
                                      "lines join sets with shared leading-edge genes."] * 2))
        elif plot == "Leading-edge heatmap":
            term = st.selectbox("Gene set", list(t["term"]), key=f"{p}_le_{k}")
            row = t[t["term"] == term].iloc[0]
            genes = [g for g in str(row.get("leading_edge", "")).split(";") if g]
            names = res.table["gene_name"]
            ids, _ = match_genes(genes, names)
            c = st.columns(3)
            scale = c[0].selectbox("Values", list(H.SCALES), format_func=H.SCALES.get, key=f"{p}_le_scale_{k}")
            method = c[1].selectbox("Linkage", H.LINKAGES, key=f"{p}_le_method_{k}")
            kcut = c[2].number_input("Gene clusters", 0, 10, 0, key=f"{p}_le_k_{k}")
            if not ids:
                st.info("None of the leading-edge genes is in the count table. Check that the gene set library fits the organism.")
                return
            hm = H.prepare(res.normalized, ids, names, samples=res.samples, scale=scale, method=method,
                           k=int(kcut), order_by=[res.settings.factor])
            ann = [res.settings.factor]
            title = f"Leading edge: {P._short(term, 60)}"
            ui.figure(ws, f"{p}_leheat_{k}_{ui.slug(term)[:40]}", P.heatmap(hm, res.samples, ann, title),
                      lambda: S.heatmap(hm, res.samples, ann, title), section=SECTION, title=title,
                      **words(kind, "One row per core gene of the set, one column per replicate. Colour: above or below the gene's own average."))
            if st.button("Save leading-edge genes as a gene list", key=f"{p}_le_save_{k}",
                         icon=":material/bookmark_add:"):
                used = ui.save_gene_list(ws, f"Leading edge {term[:40]}", ids, "GSEA")
                st.toast(f"Saved '{used}'")
        else:
            lfc = fold_changes(res, gene_key(res, sets))
            m = T.gene_term_matrix(t.sort_values("fdr"), lfc, top)
            sym = res.table["gene_name"].dropna().astype(str) if "gene_name" in res.table else pd.Series(dtype=str)
            case = {g.upper(): g for g in sym}  # gene sets are upper case: show the dataset's own spelling (Chac2)
            m = m.rename(columns=lambda g: case.get(str(g).upper(), g))
            ui.figure(ws, f"{p}_heat_{k}", P.gene_concept_heatmap(m, name), lambda: S.gene_concept_heatmap(m, name),
                      section=SECTION, title=f"GSEA genes in terms: {name}",
                      **words(kind, *["Leading-edge genes of the top gene sets, coloured by log2 fold change."] * 2))


MODULE = EnrichGSEA(
    id="enrich_gsea",
    name="GSEA",
    category="Gene sets & pathways",
    description="Preranked GSEA with Enrichr libraries or your own GMT; bar, dot, multi-curve enrichment, ridge, "
                "enrichment-map and leading-edge heatmap views.",
    icon=":material/stacked_line_chart:",
    requires=("de",),
    provides=("gsea",),
    order=20,
)
