"""Co-expression modules (WGCNA-style): gene modules, their link to sample traits, and their genes."""

from __future__ import annotations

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


class Coexpression(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Co-expression modules")
        st.write("Groups genes that rise and fall together across samples (a WGCNA-style network), then asks which "
                 "modules follow your groups or measurements. Works best with 15 or more samples.")
        if not ui.needs(ws, self):
            return
        n = ws.active_counts().shape[1]
        if n < 6:
            st.info(f"You have {n} samples; co-expression modules need at least 6.")
            return
        c = st.columns(4)
        n_genes = c[0].number_input("Most variable genes", 500, 10000, 2000, 500, key="cx_n",
                                    help="More genes take longer (time grows with the square).")
        power = c[1].number_input("Soft-threshold power (0 = automatic)", 0, 30, 0, key="cx_power")
        min_size = c[2].number_input("Smallest module", 10, 500, 30, key="cx_min")
        signed = c[3].toggle("Signed network", True, key="cx_signed",
                             help="Signed: genes in a module go up together. Unsigned also groups opposite genes.")
        merge = st.slider("Merge modules whose eigengenes correlate above", 0.6, 1.0, 0.75, 0.05, key="cx_merge")
        key = f"cx::{int(n_genes)}::{int(power)}::{int(min_size)}::{signed}::{merge}::{'_'.join(sorted(ws.excluded))}"
        if st.button("Find modules", type="primary", icon=":material/play_arrow:", key="cx_run"):
            values = transformed(ws, 10, "vst")
            try:
                res = ui.long_task("Building the co-expression network", CX.find_modules, values,
                                   ws.counts.gene_names, int(n_genes), int(power) or None, signed, int(min_size),
                                   0.99, round(1 - merge, 3), estimate=5 + (n_genes / 1000) ** 2 * 4)
            except ValueError as e:
                st.error(str(e))
                return
            ws.cache[key] = res
            ws.put("modules", f"{len(res.sizes)} modules (power {res.power})", res)
        res = ws.cache.get(key)
        if res is None:
            return
        if res.sizes.empty:
            st.warning("No module reached the minimum size. Lower 'Smallest module' or use more genes.")
            return
        st.caption(" ".join(res.log))
        ui.figure(ws, "cx_power", P.soft_threshold(res.fit, res.power), lambda: S.soft_threshold(res.fit, res.power),
                  section=SECTION, title="Soft-threshold power",
                  caption="The power makes the network close to scale-free (R² near 0.8) while keeping connections.")
        samples = ws.active_samples()
        cols = st.multiselect("Traits (sample sheet columns)", list(samples.columns),
                              default=ws.factor_columns()[:3], key="cx_traits")
        me = res.eigengenes.copy()
        me.index = [f"M{m}" for m in me.index]
        sizes = {f"M{m}": int(s) for m, s in res.sizes.items()}
        if cols:
            traits = CX.trait_table(samples, cols)
            r, p = CX.module_trait(me, traits)
            text = r.round(2).astype(str) + p.map(_stars)
            rlab = r.rename(index=lambda m: f"{m} ({sizes.get(m, 0)})")
            text.index = rlab.index
            ui.figure(ws, "cx_trait", P.matrix_heatmap(rlab, "Module-trait correlation", True, "r", text=text,
                                                       cluster_rows=False),
                      lambda: S.matrix_heatmap(rlab, "Module-trait correlation", True, "r", text=text,
                                               cluster_rows=False),
                      section=SECTION, title="Module-trait correlation",
                      caption="Pearson r between each module's eigengene (its first principal component) and each "
                              "trait; groups are coded 0/1. * p < 0.05, ** p < 0.01, *** p < 0.001.")
        tab = res.genes[res.genes["module"] > 0].copy()
        tab["module"] = "M" + tab["module"].astype(str)
        mods = list(sizes)
        m = st.selectbox("Module", mods, key="cx_mod", format_func=lambda x: f"{x} ({sizes[x]} genes)")
        g_by = ws.factor_columns()[0] if ws.factor_columns() else None
        if g_by:
            ui.figure(ws, f"cx_me_{m}", P.gene_panel(me, [m], {m: f"{m} eigengene"}, samples, g_by, log=False,
                                                     ncols=1, ylab="eigengene"),
                      lambda: S.gene_panel(me, [m], {m: f"{m} eigengene"}, samples, g_by, log=False, ncols=1,
                                           ylab="eigengene"),
                      section=SECTION, title=f"{m} eigengene by {g_by}")
        genes = tab[tab["module"] == m].sort_values("kME", ascending=False)
        st.markdown(f"**Save {m}** (top hub genes first)")
        top = st.slider("Genes to save (highest module membership first)", 5, len(genes), len(genes), key=f"cx_top_{m}") \
            if len(genes) > 5 else len(genes)
        gene_list_buttons(ws, list(genes["gene_id"].head(top)), f"Module {m}", f"cx_save_{m}", "co-expression module")
        ui.gene_table(genes.set_index("gene_id"), f"cx_tbl_{m}", title=f"Genes in {m}",
                      show_label="Highlight the genes I click", what="genes",
                      download_name=f"module {m} genes",
                      column_config={"kME": st.column_config.NumberColumn(format="%.2f",
                                                                          help="Correlation with the eigengene")})
        ui.table_download(tab.set_index("gene_id"), "all module genes", "cx_dl_all")


MODULE = Coexpression(
    id="coexpression",
    name="Co-expression modules",
    category="Bulk RNA-seq",
    description="WGCNA-style gene modules, their correlation with groups and measurements, hub genes, and GO of "
                "each module.",
    icon=":material/hub:",
    requires=("counts",),
    provides=("modules",),
    order=60,
)
