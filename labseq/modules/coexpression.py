"""Co-expression modules with WGCNA (PyWGCNA): network, modules, their link to sample traits, and hub genes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import plots as P
from labseq import resources as RS
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import coexpression as CX
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules.compare_de import gene_list_buttons
from labseq.modules.rnaseq_qc import transformed

SECTION = "Co-expression modules"


def _stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _wgcna_seconds(n_genes: int, block: int) -> float:
    """Rough run time (measured: 15,000 genes in 3 blocks of 5,000 took ~40 s on a laptop)."""
    per = min(n_genes, block)
    n_blocks = -(-n_genes // per) if per else 1
    return 10 + n_blocks * (per / 1000) ** 2 * 0.5 + n_genes / 1000 * 0.6


def _settings(ws: Workspace) -> tuple[str, tuple] | None:
    ui.undo_reset("cx_", st.columns([1, 2])[0],
                  keys=("cx_scope", "cx_n", "cx_block", "cx_power", "cx_min", "cx_deep", "cx_signed", "cx_merge"))
    scope = st.segmented_control("Genes", ["Most variable genes", "Whole transcriptome"], key="cx_scope",
                                 default="Most variable genes",
                                 help="Whole transcriptome: every expressed gene, built in blocks of correlated genes "
                                      "like R's blockwiseModules, so it fits in memory.") or "Most variable genes"
    whole = scope == "Whole transcriptome"
    c = st.columns(5)
    if whole:
        n_expr = len(transformed(ws, 10, "vst"))
        block = c[0].selectbox("Block size (genes)", [3000, 4000, 5000, 6000, 8000, 10000], 2, key="cx_block",
                               help="Genes are split into blocks of correlated genes; each block gets its own network "
                                    "and gene tree, then modules are merged across blocks. Bigger blocks are closer "
                                    "to one network but need more memory (memory grows with the square).")
        n_genes = 0
        n_blocks = max(1, -(-n_expr // int(block)))
        secs = _wgcna_seconds(n_expr, int(block))
        st.caption(f"All {n_expr:,} expressed genes (at least 10 reads in total) in about {n_blocks} block"
                   f"{'s' if n_blocks > 1 else ''}: roughly {'under a minute' if secs < 60 else f'{secs / 60:.0f} min'} "
                   f"and {RS.estimate_wgcna(min(n_expr, int(block)), ws.active_counts().shape[1]):.1f} GB of memory.")
    else:
        block = 10000
        n_genes = c[0].number_input("Most variable genes", 500, 10000, 2000, 500, key="cx_n",
                                    help="More genes take longer (time grows with the square). For every expressed "
                                         "gene, pick Whole transcriptome.")
    power = c[1].number_input("Soft-threshold power (0 = automatic)", 0, 30, 0, key="cx_power",
                              help=ui.HELP["soft power"])
    min_size = c[2].number_input("Smallest module", 10, 500, 30, key="cx_min")
    deep = c[3].selectbox("Split sensitivity (deepSplit)", [0, 1, 2, 3, 4], 2, key="cx_deep",
                          help="Dynamic tree cut: higher values split the tree into more, smaller modules.")
    signed = c[4].toggle("Signed network", True, key="cx_signed",
                         help="Signed: genes in a module go up together. Unsigned also groups opposite genes.")
    merge = st.slider("Merge modules whose eigengenes correlate above", 0.6, 1.0, 0.75, 0.05, key="cx_merge")
    key = (f"cx::{int(n_genes)}::{int(block)}::{int(power)}::{int(min_size)}::{deep}::{signed}::{merge}::"
           f"{'_'.join(sorted(ws.excluded))}")
    return key, (int(n_genes), int(power) or None, signed, int(min_size), 0.99, round(1 - merge, 3), None, int(deep),
                 int(block))


class Coexpression(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Co-expression modules (WGCNA)")
        st.write("Groups genes that rise and fall together across samples with WGCNA (weighted gene co-expression "
                 "network analysis, via PyWGCNA), then asks which modules follow your groups or measurements and "
                 "which genes are their hubs. Works best with 15 or more samples.")
        if not ui.needs(ws, self):
            return
        n = ws.active_counts().shape[1]
        if n < 6:
            st.info(f"You have {n} samples; co-expression modules need at least 6.")
            return
        if n < 15:
            st.warning(f"You have {n} samples; WGCNA recommends 15 or more. With fewer, chance correlations are "
                       "strong and modules can change when you add or leave out a sample. Use the modules for ideas, "
                       "not as evidence.", icon=":material/warning:")
        key, args = _settings(ws)
        if st.button("Find modules", type="primary", icon=":material/play_arrow:", key="cx_run"):
            values = transformed(ws, 10, "vst")
            try:
                n_use = min(args[0] or len(values), len(values))
                per_block = min(n_use, args[8])
                res = ui.long_task("Building the WGCNA network", CX.find_modules, values, ws.counts.gene_names,
                                   *args[:6], deep_split=args[7], block_size=args[8],
                                   estimate=_wgcna_seconds(n_use, args[8]),
                                   memory_gb=RS.estimate_wgcna(per_block, values.shape[1]))
            except Exception as e:  # noqa: BLE001
                ui.problem(e, what="The co-expression network could not be built")
                return
            ws.cache[key] = res
            ws.put("modules", f"{len(res.sizes)} modules (power {res.power})", res, settings={
                "genes": f"{args[0]:,} most variable" if args[0] and args[0] < len(values)
                else f"all {len(values):,} expressed", "blocks": len(res.blocks) or 1,
                "soft-threshold power": res.power if args[1] else f"{res.power} (automatic)",
                "network": "signed" if args[2] else "unsigned", "smallest module": args[3], "deepSplit": args[7],
                "merge eigengenes above": round(1 - args[5], 3), "expression": "VST", "samples": values.shape[1]})
        res = ws.cache.get(key)
        if res is None:
            return
        if res.sizes.empty:
            st.warning("No module reached the minimum size. Lower 'Smallest module', raise the split sensitivity "
                       "or use more genes.")
            return
        st.caption(" ".join(res.log))
        values = transformed(ws, 10, "vst")
        samples = ws.active_samples()
        me = res.eigengenes.copy()
        me.index = [res.label(m) for m in me.index]
        sizes = {res.label(m): int(s) for m, s in res.sizes.items()}
        t_net, t_tom, t_trait, t_mod, t_all, t_go = ui.tabs(["Network", "Topological overlap",
                                                             "Modules and traits", "Module explorer", "All modules",
                                                             "Module GO"])

        with t_net:
            ui.figure(ws, "cx_power", P.soft_threshold(res.fit, res.power),
                      lambda: S.soft_threshold(res.fit, res.power), section=SECTION, title="Soft-threshold power",
                      caption="WGCNA's pickSoftThreshold: the power makes the network close to scale-free (R² near "
                              "0.8) while keeping enough connections (mean connectivity). Below 0: more genes with "
                              "many links than with few, the opposite of scale-free. When no power reaches 0.8, the "
                              "default of the WGCNA authors for this number of samples is used.")
            bars = {"Dynamic tree cut": res.dynamic.values, "Merged modules": res.genes["module"].values} \
                if res.dynamic is not None else {"Modules": res.genes["module"].values}
            z_link = res.linkage
            blocks = getattr(res, "blocks", None) or []
            if blocks:
                b = st.selectbox("Gene tree of block", range(len(blocks)), key="cx_tree_block",
                                 format_func=lambda i: f"Block {i + 1} ({len(blocks[i]['genes']):,} genes, "
                                                       f"{blocks[i]['n_modules']} modules before merging)")
                z_link = blocks[b]["linkage"]
                bars = {k_: np.asarray(v_)[blocks[b]["genes"]] for k_, v_ in bars.items()}
            ui.figure(ws, "cx_dendro", P.module_dendrogram(z_link, bars),
                      lambda: S.module_dendrogram(z_link, bars), section=SECTION,
                      title="Gene dendrogram and module colours",
                      caption="Genes clustered on topological overlap dissimilarity (1 - TOM). The colour bars show "
                              "the modules found by the dynamic tree cut and after merging similar modules; grey "
                              "genes belong to no module.")
            ui.figure(ws, "cx_sizes", P.module_sizes(res.sizes), lambda: S.module_sizes(res.sizes),
                      section=SECTION, title="Module sizes")

        with t_tom:
            self._tom(ws, res)

        with t_trait:
            cols = st.multiselect("Traits (sample sheet columns)", list(samples.columns),
                                  default=ws.factor_columns()[:3], key="cx_traits")
            traits = CX.trait_table(samples, cols) if cols else pd.DataFrame(index=samples.index)
            if cols and not traits.empty:
                r, p = CX.module_trait(me, traits)
                p = CX.adjust_all(p)
                clus = st.toggle("Cluster modules", False, key="cx_trait_cluster")
                if clus and len(r) > 2:
                    from scipy.cluster.hierarchy import leaves_list, linkage

                    o = leaves_list(linkage(r.values, "average"))
                    r, p = r.iloc[o], p.iloc[o]
                rlab = r.rename(index=lambda m: f"{m} ({sizes.get(m, 0)})")
                plab = p.rename(index=lambda m: f"{m} ({sizes.get(m, 0)})")
                ev = ui.figure(ws, "cx_trait", P.module_trait_map(rlab, plab),
                               lambda: S.module_trait_map(rlab, plab), section=SECTION,
                               title="Module-trait relationships", select=True,
                               caption="Pearson r between each module's eigengene (its first principal component) "
                                       "and each trait, adjusted p-value in brackets (Benjamini-Hochberg "
                                       "over all modules and traits); groups are coded 0/1. Click a cell to "
                                       "open that module below (and in the Module explorer).")
                clicked = None
                try:
                    pts = ev.selection.points if ev and ev.selection else []
                    clicked = str(pts[0].get("y")) if pts else None
                except (AttributeError, IndexError, KeyError):
                    clicked = None
                order = list(r.abs().max(axis=1).sort_values(ascending=False).index)
                pick = st.pills("Open a module (strongest link to a trait first)", order, key="cx_trait_open",
                                selection_mode="single")
                target = (clicked.rsplit(" (", 1)[0] if clicked else None) or pick
                if target in sizes:
                    st.session_state["cx_mod"] = target
                    with st.container(border=True):
                        self._module_view(ws, res, values, samples, target, f"cx_tr_{ui.slug(target)}")
                        st.caption("More for this module (hub genes, network, saving) in the **Module explorer** "
                                   "tab.")
            if len(me) >= 2:
                adj, _tree = CX.eigengene_network(me)
                ui.figure(ws, "cx_menet", P.module_heatmap(adj, "Eigengene adjacency", False, "adjacency",
                                                           cluster_rows=True, cluster_cols=True),
                          lambda: S.module_heatmap(adj, "Eigengene adjacency", False, "adjacency",
                                                   cluster_rows=True, cluster_cols=True),
                          section=SECTION, title="Eigengene network",
                          caption="Adjacency (r + 1) / 2 between module eigengenes, clustered: modules close "
                                  "together form meta-modules.")
            g_by = ws.factor_columns()[0] if ws.factor_columns() else None
            if g_by:
                shown = st.multiselect("Eigengenes to plot", list(me.index), default=list(me.index)[:4],
                                       key="cx_me_show")
                if shown:
                    ui.figure(ws, "cx_me", P.gene_panel(me, shown, {m: f"{m} eigengene" for m in shown}, samples,
                                                        g_by, log=False, ylab="eigengene"),
                              lambda: S.gene_panel(me, shown, {m: f"{m} eigengene" for m in shown}, samples, g_by,
                                                   log=False, ylab="eigengene"),
                              section=SECTION, title=f"Module eigengenes by {g_by}")

        with t_mod:
            labels = list(sizes)
            m_lab = st.selectbox("Module", labels, key="cx_mod", format_func=lambda x: f"{x} ({sizes[x]} genes)")
            m = int(m_lab.split()[0][1:])
            genes = res.genes[res.genes["module"] == m].sort_values("kME", ascending=False).copy()
            self._module_view(ws, res, values, samples, m_lab, f"cx_mx_{m}")
            num_traits = [c for c in traits.columns] if cols else []
            if num_traits:
                c = st.columns([2, 1, 1])
                tr = c[0].selectbox("Trait for gene significance", num_traits, key="cx_gs_trait")
                n_lab = c[1].number_input("Label hub genes", 0, 100, 10, key=f"cx_gs_nlab_{m}")
                signed = c[2].toggle("Signed (kME, r)", True, key=f"cx_gs_signed_{m}",
                                     help="Off: absolute values, as in WGCNA's verboseScatterplot.")
                genes["GS"] = CX.gene_significance(values, genes, traits[tr]).values
                hub = genes.assign(score=genes["kME"].abs() * genes["GS"].abs()).sort_values("score", ascending=False)
                hub_key = f"cx_hubtbl_{m}"
                picked = ui.table_picks(hub_key)
                ui.figure(ws, f"cx_mmgs_{m}", P.kme_gs(genes, m_lab, tr, CX.color_hex(m), int(n_lab), signed=signed,
                                                       highlight=picked),
                          lambda: S.kme_gs(genes, m_lab, tr, CX.color_hex(m), int(n_lab), signed=signed,
                                           highlight=picked),
                          section=SECTION, title=f"{m_lab}: module membership vs gene significance",
                          caption="Genes that are both central to the module (high kME) and correlated with the "
                                  "trait (high GS) are its trait-related hub genes; the labelled genes score "
                                  "highest on |kME| x |GS|. Genes you tick in the hub table below are ringed in "
                                  "red.")
                st.markdown(f"**Hub genes of {m_lab}** for {tr} (|kME| x |GS|)")
                ui.gene_table(hub.set_index("gene_id")[["gene_name", "kME", "GS", "kWithin", "score"]].head(50),
                              hub_key, title="Top 50 hub genes", what="genes", height=260,
                              show_label="Show the genes I tick on the plot",
                              download_name=f"hub genes {m_lab} {tr}",
                              column_config={c_: st.column_config.NumberColumn(format="%.2f")
                                             for c_ in ("kME", "GS", "score")})
            else:
                st.caption("Pick traits under 'Modules and traits' to see gene significance and trait hub genes.")
            n_hub = st.slider("Hub genes in the network", 10, min(100, max(10, len(genes))), min(30, len(genes)),
                              key=f"cx_nhub_{m}") if len(genes) > 10 else len(genes)
            link = st.segmented_control("Link hub genes by", ["Topological overlap (TOM)", "Correlation"],
                                        default="Topological overlap (TOM)", key=f"cx_link_{m}") or "Correlation"
            edges, ids = (CX.hub_tom_module_edges(res, m, int(n_hub)) if link.startswith("Topological")
                          else ([], []))
            if not len(ids):
                if link.startswith("Topological"):
                    st.caption("The saved result has no TOM for these genes (made by an older version): linking by "
                               "correlation. Run the analysis again for TOM links.")
                edges, ids = CX.hub_edges(res, values, m, int(n_hub))
            if len(ids) >= 3 and len(edges):
                pos = CX.layout(edges, ids)
                kin = genes.set_index("gene_id")["kWithin"].to_dict()
                kme = genes.set_index("gene_id")["kME"].to_dict()
                names = genes.set_index("gene_id")["gene_name"].to_dict()
                top = ids[:5]
                ui.figure(ws, f"cx_net_{m}",
                          P.network(edges, ids, pos, kme, kin, top, f"{m_lab} hub genes", "kME", names),
                          lambda: S.network(edges, ids, pos, kme, kin, top, f"{m_lab} hub genes", "kME", names),
                          section=SECTION, title=f"{m_lab} hub gene network",
                          caption="The genes with the highest module membership, coloured by kME and linked by their "
                                  "strongest topological overlap (or correlation). Size: connectivity within the "
                                  "module (kWithin); the five top hubs are outlined.")
            e_cy, n_cy = CX.cytoscape_tables(res, m)
            if len(e_cy):
                with st.expander("Export this module's network for Cytoscape", icon=":material/share:"):
                    st.caption("Like WGCNA's exportNetworkToCytoscape: each gene with its 10 strongest topological-"
                               "overlap partners in the module (weight = TOM), and a node table with module, kME "
                               "and kWithin. In Cytoscape: File > Import > Network from File (edges), then Table "
                               "from File (nodes).")
                    cut = st.slider("Keep links with TOM at least", 0.0, float(round(e_cy["weight"].max(), 2)), 0.0,
                                    0.01, key=f"cx_cy_cut_{m}")
                    e_keep = e_cy[e_cy["weight"] >= cut]
                    cc = st.columns(2)
                    cc[0].download_button(f"Edges ({len(e_keep)})", e_keep.to_csv(sep="\t", index=False),
                                          f"{m_lab.replace(' ', '_')}_edges.txt", "text/tab-separated-values",
                                          key=f"cx_cy_e_{m}", icon=":material/download:", width="stretch")
                    cc[1].download_button(f"Nodes ({len(n_cy)})", n_cy.to_csv(sep="\t", index=False),
                                          f"{m_lab.replace(' ', '_')}_nodes.txt", "text/tab-separated-values",
                                          key=f"cx_cy_n_{m}", icon=":material/download:", width="stretch")
            self._genes_in_module(ws, res, values, genes, m, m_lab, traits if cols else None)

        with t_all, ui.guarded("All modules"):
            self._all_modules(ws, res, values, samples, me, sizes)

        with t_go, ui.guarded("Module GO"):
            self._module_go(ws, res, key)

    def _module_view(self, ws: Workspace, res, values: pd.DataFrame, samples: pd.DataFrame, m_lab: str, k: str) -> None:
        """Genes x samples z-scores of one module, samples ordered by group, eigengene on top."""
        m = int(m_lab.split()[0][1:])
        genes = res.genes[res.genes["module"] == m].sort_values("kME", ascending=False)
        factors = ws.factor_columns()
        c = st.columns([2, 1, 1])
        by = c[0].selectbox("Order and colour samples by", ["(none)", *factors], index=1 if factors else 0,
                            key=f"{k}_by")
        kind = c[1].segmented_control("Eigengene as", ["bar", "line"], default="bar", key=f"{k}_kind") or "bar"
        n_max = c[2].number_input("At most genes", 10, 2000, min(200, len(genes)), 10, key=f"{k}_n",
                                  help="The genes with the highest module membership.")
        ids = [g for g in genes["gene_id"].head(int(n_max)) if g in values.index]
        cols_ = [s_ for s_ in values.columns if s_ in samples.index]
        groups = samples[by].astype(str) if by != "(none)" and by in samples.columns else None
        if groups is not None:
            cols_ = sorted(cols_, key=lambda s_: (str(groups.get(s_, "")), s_))
        sub = values.loc[ids, cols_]
        z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, 1), axis=0)
        me = res.eigengenes.loc[m] if m in res.eigengenes.index else None
        if me is None:
            me = res.eigengenes.rename(index=res.label).loc[m_lab]
        names = genes.set_index("gene_id")["gene_name"].to_dict()
        title = f"{m_lab}: {len(ids)} genes"
        ui.figure(ws, f"{k}_expr", P.module_expression(z, me, groups, CX.color_hex(m), title, kind, names),
                  lambda: S.module_expression(z, me, groups, CX.color_hex(m), title, kind, names), section=SECTION,
                  title=f"{m_lab}: expression and eigengene",
                  caption="Each row a gene (highest module membership first), z-scored across samples; the bars "
                          "on top are the module eigengene (its first principal component) per sample.")

    def _genes_in_module(self, ws: Workspace, res, values: pd.DataFrame, genes: pd.DataFrame, m: int, m_lab: str,
                         traits: pd.DataFrame | None) -> None:
        """Full gene list of one module with kME and GS: copy, CSV, gene lists, and every module in one Excel."""
        st.subheader(f"Genes in {m_lab}")
        show = genes.drop(columns=["module"]).set_index("gene_id")
        ui.gene_table(show, f"cx_tbl_{m}", title=f"All {len(show)} genes of {m_lab} (hub genes first)",
                      show_label="Highlight the genes I click", what="genes", download_name=f"module {m_lab} genes",
                      column_config={"kME": st.column_config.NumberColumn(format="%.2f", help=ui.HELP["kME"]),
                                     "kWithin": st.column_config.NumberColumn(
                                         format="%.1f", help="Connectivity with the other genes of the module"),
                                     "kTotal": st.column_config.NumberColumn(
                                         format="%.1f", help="Connectivity with all genes in the network"),
                                     "GS": st.column_config.NumberColumn(
                                         format="%.2f", help="Gene significance: r with the chosen trait")})
        names = [str(n) for n in genes["gene_name"].fillna(genes["gene_id"])]
        c = st.columns(3)
        with c[0].popover("Copy gene names", icon=":material/content_copy:", width="stretch"):
            st.caption("One gene per line. Use the copy icon at the top right of the box.")
            st.code("\n".join(names), language=None, height=260)
        c[1].download_button("CSV (this module)", show.to_csv(), f"{m_lab.replace(' ', '_')}_genes.csv", "text/csv",
                             key=f"cx_csv_{m}", icon=":material/download:", width="stretch")
        c[2].download_button("Excel (all modules)", lambda: self._modules_xlsx(res, values, traits), "WGCNA_modules.xlsx",
                             "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"cx_xlsx_{m}",
                             icon=":material/table_view:", width="stretch",
                             help="One sheet per module (genes with kME, kWithin and, if traits are picked, GS for "
                                  "each trait) plus a summary sheet.")
        top_n = st.slider("Genes to send to Gene lists (highest module membership first)", 5, len(genes), len(genes),
                          key=f"cx_top_{m}") if len(genes) > 5 else len(genes)
        gene_list_buttons(ws, list(genes["gene_id"].head(top_n)), f"Module {m_lab}", f"cx_save_{m}",
                          "co-expression module")

    def _modules_xlsx(self, res, values: pd.DataFrame, traits: pd.DataFrame | None) -> bytes:
        import io

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            summ = pd.DataFrame({"module": [res.label(m) for m in res.sizes.index], "genes": res.sizes.values})
            summ.to_excel(xw, sheet_name="Summary", index=False)
            for m in res.sizes.index:
                if int(m) == 0:
                    continue
                g = res.genes[res.genes["module"] == m].sort_values("kME", ascending=False).drop(columns=["module"])
                if traits is not None and not traits.empty:
                    for t in traits.columns:
                        g[f"GS {t}"] = CX.gene_significance(values, g, traits[t]).values
                name = "".join(ch for ch in res.label(m) if ch not in "[]:*?/\\")[:31]
                g.to_excel(xw, sheet_name=name, index=False)
        return buf.getvalue()

    def _all_modules(self, ws: Workspace, res, values: pd.DataFrame, samples: pd.DataFrame, me: pd.DataFrame,
                     sizes: dict) -> None:
        """Every module side by side: block heatmap, eigengene heatmap, eigengene lines and the eigengene tree."""
        labels = [m for m in sizes if not m.lower().startswith(("m0", "grey"))]
        if not labels:
            st.info("No modules to show: lower 'Smallest module' or use more genes, and run the analysis again.", icon=":material/info:")
            return
        colors = {res.label(m): CX.color_hex(m) for m in res.sizes.index}
        factors = ws.factor_columns()
        c = st.columns([3, 1, 1])
        shown = c[0].multiselect("Modules", labels, default=labels[:12], key="cx_all_mods",
                                 format_func=lambda x: f"{x} ({sizes[x]})",
                                 help="Tick the modules to show; all of them are compared on this tab.")
        by = c[1].selectbox("Group samples by", ["(none)", *factors], index=1 if factors else 0, key="cx_all_by")
        n_per = c[2].number_input("Genes per module", 10, 500, 40, 10, key="cx_all_n",
                                  help="Big modules are subsampled to their genes with the highest kME.")
        if not shown:
            st.caption("Pick at least one module.")
            return
        groups = samples[by].astype(str) if by != "(none)" and by in samples.columns else None
        cols_ = [s_ for s_ in values.columns if s_ in samples.index]
        if groups is not None:
            cols_ = sorted(cols_, key=lambda s_: (str(groups.get(s_, "")), s_))
        ids, mod_of = [], {}
        for lab in shown:
            m = int(lab.split()[0][1:])
            g = res.genes[res.genes["module"] == m].sort_values("kME", ascending=False)
            for gid in [x for x in g["gene_id"] if x in values.index][:int(n_per)]:
                ids.append(gid)
                mod_of[gid] = lab
        sub = values.loc[ids, cols_]
        z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, 1), axis=0)
        mo = pd.Series(mod_of)
        tag = ui.slug("_".join(shown))[:40]
        ui.figure(ws, f"cx_all_heat_{tag}", P.modules_heatmap(z, mo, colors, groups),
                  lambda: S.modules_heatmap(z, mo, colors, groups), section=SECTION,
                  title="All modules: expression in module blocks",
                  caption=f"Up to {int(n_per)} genes per module (highest module membership first), z-scored across "
                          "samples; a colour bar on the left marks the module.")
        mes = me.loc[[m for m in shown if m in me.index], cols_]
        ui.figure(ws, f"cx_all_me_{tag}", P.eigengene_heatmap(mes, groups), lambda: S.eigengene_heatmap(mes, groups),
                  section=SECTION, title="Module eigengenes (modules x samples)",
                  caption="Each module's eigengene (its first principal component) per sample.")
        if groups is not None:
            mode = st.segmented_control("Eigengene lines", ["overlay", "small multiples"], default="small multiples",
                                        key="cx_all_mode") or "small multiples"
            ui.figure(ws, f"cx_all_lines_{tag}_{mode[0]}", P.eigengene_lines(mes, groups, colors, mode),
                      lambda: S.eigengene_lines(mes, groups, colors, mode), section=SECTION,
                      title=f"Module eigengenes by {by}", caption="Group mean ± standard error of each eigengene.")
        else:
            st.caption("Pick a sample-sheet column under 'Group samples by' to plot eigengenes per group.")
        if len(mes) < 3:
            st.caption("Pick at least 3 modules to see the eigengene dendrogram and their correlations.")
            return
        ui.figure(ws, f"cx_all_tree_{tag}", P.eigengene_dendrogram(mes, colors),
                  lambda: S.eigengene_dendrogram(mes, colors), section=SECTION,
                  title="Eigengene dendrogram and correlation",
                  caption="Modules clustered on 1 - r between their eigengenes (average linkage); modules that join "
                          "low in the tree behave alike and may be one biological program.")

    def _module_go(self, ws: Workspace, res, key: str) -> None:
        st.caption("Which GO terms or pathways each module is enriched for (over-representation against all genes "
                   "in the network).")
        ui.figure(ws, "cx_sizes_go", P.module_sizes(res.sizes), lambda: S.module_sizes(res.sizes),
                  section=SECTION, title="Module sizes")
        picked = ui.gene_set_picker("cx_go", ws)
        if picked is None:
            return
        lib, sets = picked
        gk = f"{key}::go::{lib}"
        if st.button("Test every module", type="primary", icon=":material/play_arrow:", key="cx_go_run"):
            try:
                ws.cache[gk] = ui.long_task("Testing gene sets for every module", CX.module_go, res, sets, lib,
                                            estimate=3 * len(res.sizes))
            except Exception as e:  # noqa: BLE001
                ui.problem(e, what="The modules could not be tested")
        tables = {m: t for m, t in (ws.cache.get(gk) or {}).items() if t is not None and not t.empty}
        if not tables:
            if gk in ws.cache:
                st.info("No gene set overlapped the module genes. Check that the library matches the organism.",
                        icon=":material/info:")
            return
        c = st.columns(2)
        top = c[0].slider("Terms per module", 2, 15, 5, key="cx_go_top")
        show = c[1].multiselect("Modules", list(tables), default=list(tables)[:8], key="cx_go_mods")
        sub = {m: tables[m] for m in show}
        if sub:
            ui.figure(ws, f"cx_go_{ui.slug(lib)[:40]}_{len(sub)}", P.ora_compare(sub, int(top)),
                      lambda: S.ora_compare(sub, int(top)), section=SECTION, title=f"Module enrichment: {lib}",
                      caption="Dot size: genes of the module in the term; colour: adjusted p-value.")
        m = st.selectbox("Terms of one module", list(tables), key="cx_go_one")
        t = tables[m]
        ui.table_download(t, f"{m} {lib}", f"cx_go_dl_{ui.slug(m)}")
        st.dataframe(t[[c_ for c_ in ("term", "padj", "overlap", "odds_ratio", "genes") if c_ in t.columns]].head(50),
                     hide_index=True, width="stretch")


def _tom_views(self, ws: Workspace, res) -> None:
    """Different views of the topological overlap (TOM): how much two genes share their network neighbours."""
    st.caption(ui.HELP.get("TOM", "Topological overlap (TOM): how strongly two genes share network neighbours, "
                                  "from 0 (none) to 1 (the same neighbours). WGCNA builds modules from it."))
    mods_s = res.genes.set_index("gene_id")["module"]
    names = res.genes.set_index("gene_id")["gene_name"].to_dict()
    tom = res.tom
    if tom is not None and len(tom) > 2:
        st.subheader("TOM heatmap (TOM plot)")
        c = st.columns(3)
        n_max = len(tom)
        n = c[0].slider("Genes shown (random sample)", min(50, n_max), n_max, min(400, n_max), 50 if n_max > 100
                        else 1, key="cx_tom_n", help="More genes show finer structure but draw more slowly. The "
                                                     "same genes are always picked for the same number.")
        power = c[1].select_slider("Contrast (power)", [1, 2, 3, 4, 5, 7, 10], 7, key="cx_tom_pow",
                                   help="WGCNA's TOMplot raises the TOM dissimilarity to the power 7, so weak overlaps "
                                        "fade and module blocks stand out. 1 shows the raw TOM.")
        dendro = c[2].toggle("Gene tree above", True, key="cx_tom_tree")
        sub = tom
        if n < n_max:
            ids = list(tom.index[np.random.default_rng(1).choice(n_max, n, replace=False)])
            sub = tom.loc[ids, ids]
        ui.figure(ws, "cx_tom", P.tom_heatmap(sub, mods_s, power=power, dendro=dendro),
                  lambda: S.tom_heatmap(sub, mods_s, power=power, dendro=dendro), section=SECTION,
                  title="Topological overlap (TOM plot)",
                  caption=f"{len(sub)} module genes, ordered by their tree on 1 - TOM; the colour bars show their "
                          "modules. Bright blocks along the diagonal are modules; blocks off the diagonal show "
                          "modules that share neighbours.")
    else:
        st.info("Run the analysis again to see the TOM heatmap (this result was saved by an older version).")
    mt = getattr(res, "module_tom", None)
    c1 = c2 = st.container()
    with c1:
        if mt is not None and len(mt) >= 2:
            lab = mt.rename(index=res.label, columns=res.label)
            text = lab.map(lambda v: f"{v:.3f}")
            ui.figure(ws, "cx_mtom", P.module_heatmap(lab, "Mean TOM within and between modules", False,
                                                      "mean TOM", text=text, cluster_rows=True, cluster_cols=True),
                      lambda: S.module_heatmap(lab, "Mean TOM within and between modules", False, "mean TOM",
                                               text=text, cluster_rows=True, cluster_cols=True),
                      section=SECTION, title="Mean TOM within and between modules",
                      caption="Average overlap of all gene pairs: inside each module (diagonal) and between two "
                              "modules. A tight module has a high diagonal value; related modules share more.")
    with c2:
        mds = getattr(res, "mds", None)
        if mds is not None and len(mds) > 3:
            ui.figure(ws, "cx_mds", P.tom_mds(mds, labels=names), lambda: S.tom_mds(mds, labels=names),
                      section=SECTION, title="Genes placed by topological overlap (MDS)",
                      caption="Classical multidimensional scaling of 1 - TOM: genes that share many neighbours "
                              "sit close together. Each module should form its own cloud; grey genes (no module) "
                              "scatter.")
    edges, ids = CX.hub_tom_edges(res, per_module=st.slider("Hub genes per module", 3, 10, 6, key="cx_hubtom_n"))
    if len(ids) >= 3 and len(edges):
        pos = CX.layout(edges, ids)
        g = res.genes.set_index("gene_id")
        colors = {i: CX.color_hex(int(g.loc[i, "module"])) for i in ids}
        kin = g["kWithin"].to_dict()
        tops = list(res.genes[res.genes["module"] > 0].sort_values("kME", ascending=False)
                    .groupby("module").head(1)["gene_id"])
        ui.figure(ws, "cx_hubtom", P.network(edges, ids, pos, {}, kin, tops, "Hub genes of all modules (TOM)",
                                             labels=names, colors=colors),
                  lambda: S.network(edges, ids, pos, {}, kin, tops, "Hub genes of all modules (TOM)", labels=names,
                                    colors=colors),
                  section=SECTION, title="Hub genes of all modules, linked by TOM",
                  caption="The top hub genes of every module, coloured by module; each keeps its three strongest "
                          "topological-overlap links, and every two modules are joined by their single strongest "
                          "link, so related modules sit closer. The top hub of each module is outlined.")


Coexpression._tom = _tom_views


MODULE = Coexpression(
    id="coexpression",
    name="Co-expression modules",
    category="Bulk RNA-seq",
    description="WGCNA modules (PyWGCNA): soft threshold, gene dendrogram, module-trait correlation, eigengene "
                "network, module membership vs significance, and hub gene networks.",
    icon=":material/hub:",
    requires=("counts",),
    provides=("modules",),
    order=60,
)
