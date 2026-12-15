"""Differential binding / accessibility: DESeq2 on consensus peak counts, the same volcano, MA and tables as
RNA-seq, gained / lost peak sets and a click-through to the genome browser."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import chromui as CU
from labseq import plots as P
from labseq import resources as RS
from labseq import static_plots as S
from labseq import ui
from labseq.analysis.deseq import DEResult, DESettings, all_pairs, run_de
from labseq.core import chromatin as C
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace
from labseq.modules.rnaseq_de import NUM, guess_reference

SECTION = "Differential peaks"
COLS = ["gene_name", "nearest_gene", "distance_to_tss", "feature", "chrom", "start", "end", "baseMean",
        "log2FoldChange", "log2FoldChange_shrunk", "pvalue", "padj"]
WORD = {"atac": ("Opening", "Closing", "accessibility"), "chip": ("Gained", "Lost", "binding"),
        "cutrun": ("Gained", "Lost", "signal")}


def peak_de_table(cd, res: DEResult) -> pd.DataFrame:
    t = res.table.copy()
    ann = cd.consensus.reindex(t.index)
    for c in ("nearest_gene", "distance_to_tss", "feature", "chrom", "start", "end"):
        if c in ann.columns:
            t[c] = ann[c]
    t["gene_name"] = cd.peak_labels().reindex(t.index).fillna(pd.Series(t.index, index=t.index))
    return t[[c for c in COLS if c in t.columns]]


class ChromDiff(Module):
    def render(self, ws: Workspace) -> None:
        up_w, down_w, what = WORD.get(ws.assay, WORD["chip"])
        st.title(f"Differential {what}: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        samples = cd.samples.copy()
        if "group" not in samples.columns:
            samples["group"] = cd.groups()
        factors = cd.factor_columns() or (["group"] if samples["group"].nunique() >= 2 else [])
        if not factors:
            st.info("Differential peaks need at least two groups. Fill in the *group* column on the Import page.",
                    icon=":material/info:")
            return
        reps = samples["group"].value_counts()
        if reps.max() < 2:
            st.info("Each group has a single sample, so variability between replicates cannot be estimated and "
                    "p-values would not be meaningful. Fold changes are still shown, but treat them as a ranking "
                    "only.", icon=":material/info:")
        self._setup(ws, cd, samples, factors)
        store = CU.store(ws, "cde")
        if not store:
            return
        names = list(store)
        name = st.selectbox("Comparison", names, index=len(names) - 1, key=CU.key(ws, "de_pick"))
        st.divider()
        self._results(ws, cd, store[name], up_w, down_w)

    def _setup(self, ws, cd, samples, factors) -> None:
        with st.expander("New comparison", expanded=not CU.store(ws, "cde"), icon=":material/add:"):
            c = st.columns(3)
            factor = c[0].selectbox("Compare groups in", factors, key=CU.key(ws, "de_factor"))
            levels = sorted(v for v in samples[factor].astype(str).unique() if v not in ("", "nan"))
            ref = c[1].selectbox("Reference (baseline)", levels, index=guess_reference(levels),
                                 key=CU.key(ws, "de_ref", factor))
            tgt = c[2].selectbox("Test group", [x for x in levels if x != ref], key=CU.key(ws, "de_tgt", factor))
            covs = st.multiselect("Account for (batch…)", [f for f in factors if f != factor],
                                  key=CU.key(ws, "de_covs"))
            c = st.columns(4)
            alpha = c[0].number_input("Adjusted p-value cut-off", 0.0001, 0.5, 0.05, 0.01, format="%.4f",
                                      key=CU.key(ws, "de_alpha"))
            lfc = c[1].number_input("|log2 fold change| at least", 0.0, 10.0, 1.0, 0.25, key=CU.key(ws, "de_lfc"))
            minc = c[2].number_input("Min. reads per peak", 0, 1000, 10, key=CU.key(ws, "de_minc"))
            shrink = c[3].toggle("Shrink fold changes", True, key=CU.key(ws, "de_shrink"))
            st.caption("DESeq2 on the consensus peak counts (as DiffBind does by default), normalised by "
                       "reads in peaks. Positive log2FC = more signal in the test group.")
            c = st.columns([1, 2])
            go = c[0].button("Run", type="primary", icon=":material/play_arrow:", key=CU.key(ws, "de_run"),
                             disabled=cd.counts is None)
            go_all = c[1].button(f"All groups against {ref}", key=CU.key(ws, "de_all"),
                                 icon=":material/grid_view:", disabled=len(levels) < 3)
            if cd.counts is None:
                st.info("No counts: load the consensus count table, or bigWigs to estimate counts.",
                        icon=":material/info:")
            if go or go_all:
                pairs = [(ref, tgt)] if go else all_pairs(levels, ref)
                for a, b in pairs:
                    s = DESettings(factor, a, b, list(covs), int(minc), None, float(alpha), float(lfc), bool(shrink))
                    try:
                        sf = C.spikein_size_factors(cd) if cd.use_spikein else None
                        res = ui.long_task(f"DESeq2 on peaks: {b} vs {a}", run_de, cd.counts, samples, s,
                                           cd.peak_labels(), estimate=20, size_factors=sf,
                                           memory_gb=RS.estimate_deseq2(*cd.counts.shape))
                    except Exception as e:  # noqa: BLE001 - explain instead of crashing
                        st.warning(f"The comparison {b} vs {a} could not be run: {e}. This usually means too few "
                                   "replicates or too few peaks with reads.", icon=":material/info:")
                        continue
                    res.label = s.name + (f" (+{', '.join(covs)})" if covs else "")
                    CU.store(ws, "cde")[res.label] = res
                    self._auto_sets(ws, cd, res)
                    st.session_state[CU.key(ws, "de_pick")] = res.label
                st.rerun()

    @staticmethod
    def _auto_sets(ws, cd, res: DEResult) -> None:
        up_w, down_w, _ = WORD.get(ws.assay, WORD["chip"])
        sig = res.significant()
        s = res.settings
        for word, part in ((up_w, sig[sig["log2FoldChange"] > 0]), (down_w, sig[sig["log2FoldChange"] < 0])):
            if len(part):
                CU.save_peak_set(ws, f"{word} in {s.target} vs {s.reference}", cd.consensus.loc[part.index],
                                 f"differential {res.label} {word}")

    def _results(self, ws, cd, res: DEResult, up_w, down_w) -> None:
        s = res.settings
        summ = res.summary()
        c = st.columns(4)
        c[0].metric("Peaks tested", f"{summ['tested']:,}")
        c[1].metric(f"{up_w} in {s.target}", f"{summ['up']:,}")
        c[2].metric(f"{down_w} in {s.target}", f"{summ['down']:,}")
        if c[3].button("Delete comparison", key=CU.key(ws, "de_del", res.label), icon=":material/delete:"):
            del CU.store(ws, "cde")[res.label]
            st.rerun()
        st.caption(f"DESeq2 · model `{s.design}` · significant: adjusted p < {s.alpha:g} and |log2FC| ≥ "
                   f"{s.lfc_threshold:g}. {up_w} and {down_w.lower()} peaks are saved as peak sets for profile "
                   "plots, motifs and GO.")
        with st.expander("Details", icon=":material/notes:"):
            for line in res.log:
                st.write("- " + line)
        table = peak_de_table(cd, res)
        plot_tbl = table.copy()
        plot_tbl["padj"] = res.table["padj"]
        plot_tbl["pvalue"] = res.table["pvalue"]
        names = ["Volcano", "MA plot", "Peak table", "Genome view"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        k = CU.key(ws, "de", res.label)
        for kind, tab in (("volcano", "Volcano"), ("ma", "MA plot")):
            with tabs[tab], ui.guarded(tab):
                tk = f"{k}_{kind}_tbl"
                picks = ui.table_picks(tk)
                c = st.columns([1, 3])
                n_lab = c[0].number_input("Label top peaks", 0, 100, 10 if kind == "volcano" else 0,
                                          key=f"{k}_{kind}_n")
                title = f"{s.target} vs {s.reference}"
                args = dict(alpha=s.alpha, lfc=s.lfc_threshold, title=title if kind == "volcano" else f"MA: {title}",
                            n_labels=int(n_lab), labels=picks, highlight={"Picked": picks} if picks else None)
                fi, fs = (P.volcano, S.volcano) if kind == "volcano" else (P.ma_plot, S.ma_plot)
                ev = ui.figure(ws, f"{k}_{kind}", fi(plot_tbl, **args), lambda fs=fs, args=args: fs(plot_tbl, **args),
                               section=SECTION, title=f"{tab}: {title}", select=True)
                sel = P.selected_gene_ids(ev)
                if sel:
                    st.caption(f"{len(sel)} peaks picked on the plot")
                    CU.browser_buttons(cd, sel, f"{k}_{kind}_sel")
                    CU.save_set_button(ws, cd.consensus.loc[[i for i in sel if i in cd.consensus.index]],
                                       "Picked on volcano", f"{k}_{kind}_selsave", "picked")
                picked = ui.gene_table(table, tk, title="Peaks (click to label and open)", column_config=NUM,
                                       search_cols=("nearest_gene", "gene_name"), what="peaks")
                CU.browser_buttons(cd, picked, f"{tk}_gb")
        with tabs["Peak table"], ui.guarded("Peak table"):
            sig_only = st.toggle("Significant only", True, key=f"{k}_sigonly")
            t = table.loc[res.significant().index] if sig_only else table
            picked = ui.gene_table(t, f"{k}_tbl", title=f"{len(t):,} peaks", column_config=NUM,
                                   search_cols=("nearest_gene", "gene_name"), what="peaks",
                                   download_name=f"differential peaks {res.label}")
            CU.browser_buttons(cd, picked, f"{k}_tbl_gb")
            if "nearest_gene" in t.columns:
                c = st.columns([3, 1])
                genes = sorted(set(t["nearest_gene"].dropna().astype(str)) - {""})
                c[0].caption(f"{len(genes):,} nearest genes of these peaks.")
                if c[1].button("Save as gene list", key=f"{k}_genelist", icon=":material/playlist_add:",
                               help="Use the genes on the RNA-seq pages (GO, highlighting) and in Gene lists."):
                    from labseq.analysis.genelists import GeneList

                    ws.store("genelists")[f"Genes near {res.label} peaks"] = GeneList(
                        f"Genes near {res.label} peaks", genes, f"{CU.assay_name(ws)} differential peaks")
                    st.toast("Saved to Gene lists.", icon=":material/bookmark_added:")
        with tabs["Genome view"], ui.guarded("Genome view"):
            top = res.significant().head(12)
            if top.empty:
                st.info("No significant peaks to show. Lower the cut-offs or pick peaks in the table.",
                        icon=":material/info:")
            else:
                st.write("The most significant peaks; click one to open it in the genome browser.")
                CU.browser_buttons(cd, list(top.index[:6]), f"{k}_gv1")
                CU.browser_buttons(cd, list(top.index[6:12]), f"{k}_gv2")


MODULE = ChromDiff(
    id="chrom_diff",
    name="Differential peaks",
    category="Peaks",
    description="DESeq2 on consensus peak counts: volcano, MA, peak tables, gained / lost peak sets.",
    icon=":material/compare_arrows:",
    requires=("chrom", "chrom_counts"),
    order=30,
    assays=CHROM_ASSAYS,
)
