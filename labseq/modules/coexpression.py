"""Co-expression modules with WGCNA (PyWGCNA): network, modules, their link to sample traits, and hub genes."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import plots as P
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


def _settings(ws: Workspace) -> tuple[str, tuple] | None:
    c = st.columns(5)
    n_genes = c[0].number_input("Most variable genes", 500, 10000, 2000, 500, key="cx_n",
                                help="More genes take longer (time grows with the square).")
    power = c[1].number_input("Soft-threshold power (0 = automatic)", 0, 30, 0, key="cx_power",
                              help=ui.HELP["soft power"])
    min_size = c[2].number_input("Smallest module", 10, 500, 30, key="cx_min")
    deep = c[3].selectbox("Split sensitivity (deepSplit)", [0, 1, 2, 3, 4], 2, key="cx_deep",
                          help="Dynamic tree cut: higher values split the tree into more, smaller modules.")
    signed = c[4].toggle("Signed network", True, key="cx_signed",
                         help="Signed: genes in a module go up together. Unsigned also groups opposite genes.")
    merge = st.slider("Merge modules whose eigengenes correlate above", 0.6, 1.0, 0.75, 0.05, key="cx_merge")
    key = (f"cx::{int(n_genes)}::{int(power)}::{int(min_size)}::{deep}::{signed}::{merge}::"
           f"{'_'.join(sorted(ws.excluded))}")
    return key, (int(n_genes), int(power) or None, signed, int(min_size), 0.99, round(1 - merge, 3), None, int(deep))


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
        key, args = _settings(ws)
        if st.button("Find modules", type="primary", icon=":material/play_arrow:", key="cx_run"):
            values = transformed(ws, 10, "vst")
            try:
                res = ui.long_task("Building the WGCNA network", CX.find_modules, values, ws.counts.gene_names,
                                   *args[:6], deep_split=args[7], estimate=10 + (args[0] / 1000) ** 2 * 4)
            except ValueError as e:
                st.error(str(e))
                return
            ws.cache[key] = res
            ws.put("modules", f"{len(res.sizes)} modules (power {res.power})", res)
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
        t_net, t_trait, t_mod = ui.tabs(["Network", "Modules and traits", "Module explorer"])

        with t_net:
            ui.figure(ws, "cx_power", P.soft_threshold(res.fit, res.power),
                      lambda: S.soft_threshold(res.fit, res.power), section=SECTION, title="Soft-threshold power",
                      caption="WGCNA's pickSoftThreshold: the power makes the network close to scale-free (R² near "
                              "0.8) while keeping enough connections (mean connectivity).")
            bars = {"Dynamic tree cut": res.dynamic.values, "Merged modules": res.genes["module"].values} \
                if res.dynamic is not None else {"Modules": res.genes["module"].values}
            ui.figure(ws, "cx_dendro", P.module_dendrogram(res.linkage, bars),
                      lambda: S.module_dendrogram(res.linkage, bars), section=SECTION,
                      title="Gene dendrogram and module colours",
                      caption="Genes clustered on topological overlap dissimilarity (1 - TOM). The colour bars show "
                              "the modules found by the dynamic tree cut and after merging similar modules; grey "
                              "genes belong to no module.")
            c1, c2 = st.columns(2)
            with c1:
                ui.figure(ws, "cx_sizes", P.module_sizes(res.sizes), lambda: S.module_sizes(res.sizes),
                          section=SECTION, title="Module sizes")
            with c2:
                if res.tom is not None and len(res.tom) > 2:
                    mods_s = res.genes.set_index("gene_id")["module"]
                    ui.figure(ws, "cx_tom", P.tom_heatmap(res.tom, mods_s), lambda: S.tom_heatmap(res.tom, mods_s),
                              section=SECTION, title="Topological overlap (TOM)",
                              caption="TOM of up to 400 module genes, clustered. Blocks along the diagonal are "
                                      "modules.")

        with t_trait:
            cols = st.multiselect("Traits (sample sheet columns)", list(samples.columns),
                                  default=ws.factor_columns()[:3], key="cx_traits")
            traits = CX.trait_table(samples, cols) if cols else pd.DataFrame(index=samples.index)
            if cols and not traits.empty:
                r, p = CX.module_trait(me, traits)
                text = r.round(2).astype(str) + p.map(_stars)
                rlab = r.rename(index=lambda m: f"{m} ({sizes.get(m, 0)})")
                text.index = rlab.index
                clus = st.toggle("Cluster modules", False, key="cx_trait_cluster")
                ui.figure(ws, "cx_trait", P.module_heatmap(rlab, "Module-trait correlation", True, "r", text=text,
                                                           cluster_rows=clus, cluster_cols=False),
                          lambda: S.module_heatmap(rlab, "Module-trait correlation", True, "r", text=text,
                                                   cluster_rows=clus, cluster_cols=False),
                          section=SECTION, title="Module-trait correlation",
                          caption="Pearson r between each module's eigengene (its first principal component) and "
                                  "each trait; groups are coded 0/1. * p < 0.05, ** p < 0.01, *** p < 0.001.")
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
            num_traits = [c for c in traits.columns] if cols else []
            if num_traits:
                tr = st.selectbox("Trait for gene significance", num_traits, key="cx_gs_trait")
                genes["GS"] = CX.gene_significance(values, genes, traits[tr]).values
                ui.figure(ws, f"cx_mmgs_{m}", P.mm_vs_gs(genes, m_lab, tr, CX.color_hex(m)),
                          lambda: S.mm_vs_gs(genes, m_lab, tr, CX.color_hex(m)), section=SECTION,
                          title=f"{m_lab}: module membership vs gene significance",
                          caption="Genes that are both central to the module (high |kME|) and correlated with the "
                                  "trait (high |GS|) sit top right; a positive overall correlation means the module "
                                  "as a whole tracks the trait.")
            else:
                st.caption("Pick traits under 'Modules and traits' to see gene significance.")
            n_hub = st.slider("Hub genes in the network", 10, min(100, max(10, len(genes))), min(30, len(genes)),
                              key=f"cx_nhub_{m}") if len(genes) > 10 else len(genes)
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
                          caption="The genes with the highest module membership (kME), linked by their strongest "
                                  "soft-thresholded correlations. Size: connectivity within the module (kWithin); "
                                  "the five top hubs are outlined.")
            st.markdown(f"**Save {m_lab}** (top hub genes first)")
            top_n = st.slider("Genes to save (highest module membership first)", 5, len(genes), len(genes),
                              key=f"cx_top_{m}") if len(genes) > 5 else len(genes)
            gene_list_buttons(ws, list(genes["gene_id"].head(top_n)), f"Module {m_lab}", f"cx_save_{m}",
                              "co-expression module")
            show = genes.drop(columns=["module"]).set_index("gene_id")
            ui.gene_table(show, f"cx_tbl_{m}", title=f"Genes in {m_lab} (hub genes first)",
                          show_label="Highlight the genes I click", what="genes",
                          download_name=f"module {m_lab} genes",
                          column_config={"kME": st.column_config.NumberColumn(format="%.2f",
                                                                              help=ui.HELP["kME"]),
                                         "kWithin": st.column_config.NumberColumn(
                                             format="%.1f", help="Connectivity with the other genes of the module"),
                                         "kTotal": st.column_config.NumberColumn(
                                             format="%.1f", help="Connectivity with all genes in the network"),
                                         "GS": st.column_config.NumberColumn(
                                             format="%.2f", help="Gene significance: r with the chosen trait")})
            tab = res.genes[res.genes["module"] > 0].copy()
            tab["module"] = tab["module"].map(res.label)
            st.caption("Genes of every module in one table:")
            ui.table_download(tab.set_index("gene_id"), "all module genes", "cx_dl_all")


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
