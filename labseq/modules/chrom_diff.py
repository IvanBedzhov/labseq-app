"""Differential binding / accessibility: DESeq2 on consensus peak counts, the same volcano, MA and tables as
RNA-seq, gained / lost peak sets and a click-through to the genome browser."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chromui as CU
from labseq import codegen, history, trust, ui
from labseq import plots as P
from labseq import resources as RS
from labseq import static_plots as S
from labseq.analysis.deseq import DEResult, DESettings, all_pairs, fold_changes, run_de
from labseq.core import chromatin as C
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace
from labseq.modules.rnaseq_de import NUM, guess_reference

SECTION = "Differential peaks"
COLS = ["gene_name", "nearest_gene", "distance_to_tss", "feature", "chrom", "start", "end", "baseMean",
        "log2FoldChange", "log2FoldChange_shrunk", "pvalue", "padj"]
WORD = {"atac": ("Opening", "Closing", "accessibility"), "chip": ("Gained", "Lost", "binding"),
        "cutrun": ("Gained", "Lost", "signal")}
NORMS = {"peaks": "Reads in peaks (DESeq2)", "library": "Library size (all mapped reads)", "spikein": "Spike-in reads"}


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
            ui.note("Differential peaks need at least two groups. Fill in the *group* column on the Import page.")
            return
        reps = samples["group"].astype(str).value_counts()
        if reps.min() < 2:
            one = ", ".join(reps.index[reps < 2])
            st.info(f"Only one sample in: {one}. Without replicates nobody can say which differences are real, so a "
                    "comparison with such a group shows fold changes only, without p-values. Use them to pick "
                    "candidates.", icon=":material/info:")
        self._setup(ws, cd, samples, factors)
        self._untested(ws, cd)
        store = CU.store(ws, "cde")
        if not store:
            return
        names = list(store)
        name = st.selectbox("Comparison", names, index=len(names) - 1, key=CU.key(ws, "de_pick"))
        st.divider()
        self._results(ws, cd, store[name], up_w, down_w)
        ui.end_analysis_code()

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
            norms = C.norm_choices(cd) if cd.counts is not None else ["peaks"]
            c = st.columns([2, 3], vertical_alignment="bottom")
            norm = c[0].selectbox("Make samples comparable by", norms, format_func=NORMS.get,
                                  key=CU.key(ws, "de_norm"),
                                  help="Reads in peaks (DESeq2's own way) assumes that most peaks do not change. It "
                                       "corrects for a better or worse signal-to-noise, but hides a change of all "
                                       "peaks at once. Library size (all mapped reads, what DiffBind 3 uses by "
                                       "default) keeps such a change, but also keeps differences in "
                                       "signal-to-noise. Spike-in reads are the only way to tell the two apart.")
            if len(norms) == 1:
                c[1].caption("Library size and spike-in can be chosen when the mapped reads of every sample are "
                             "known (Import page: *Library size and spike-in*).")
            st.caption("DESeq2 on the reads per consensus peak. Positive log2FC = more signal in the test group.")
            if cd.counts is not None and cd.counts_source.startswith("estimated"):
                st.caption(":orange[●] The reads per peak are estimated from the bigWig signal. That is good enough to "
                           "find strong changes; for a publication load the pipeline's count table (nf-core: "
                           "consensus_peaks.*.featureCounts.txt) on the Import page.")
            c = st.columns([1, 2])
            go = c[0].button("Run", type="primary", icon=":material/play_arrow:", key=CU.key(ws, "de_run"),
                             disabled=cd.counts is None)
            go_all = c[1].button(f"All groups against {ref}", key=CU.key(ws, "de_all"),
                                 icon=":material/grid_view:", disabled=len(levels) < 3)
            if cd.counts is None:
                st.info("There are no read counts per peak yet, and the test needs them: add the consensus count table (nf-core: consensus_peaks.*.featureCounts.txt) or bigWig files, from which counts are estimated, on the Import page.",
                        icon=":material/info:")
            if go or go_all:
                pairs = [(ref, tgt)] if go else all_pairs(levels, ref)
                for a, b in pairs:
                    s = DESettings(factor, a, b, list(covs), int(minc), None, float(alpha), float(lfc), bool(shrink),
                                   norm=norm)
                    n = samples[factor].astype(str).reindex(cd.counts.columns).value_counts()
                    try:
                        sf = C.size_factors(cd, norm)
                        if min(n.get(a, 0), n.get(b, 0)) < 2:
                            res = fold_changes(cd.counts, samples, s, cd.peak_labels(), sf)
                            res.label = f"{s.name} (not tested)"
                            ws.put(ws.chrom_kind("cfc"), res.label, res)
                            st.session_state[CU.key(ws, "fc_pick")] = res.label
                            continue
                        res = ui.long_task(f"DESeq2 on peaks: {b} vs {a}", run_de, cd.counts, samples, s,
                                           cd.peak_labels(), estimate=20, size_factors=sf,
                                           memory_gb=RS.estimate_deseq2(*cd.counts.shape))
                    except Exception as e:  # noqa: BLE001 - explain instead of crashing
                        st.warning(f"The comparison {b} vs {a} could not be run: {e}. This usually means too few "
                                   "replicates or too few peaks with reads.", icon=":material/info:")
                        continue
                    res.label = s.name + (f" (+{', '.join(covs)})" if covs else "") + (
                        f" [{NORMS[norm].split(' (')[0].lower()}]" if norm != norms[0] else "")
                    CU.store(ws, "cde")[res.label] = res
                    history.record(ws, ws.chrom_kind("cde"), res.label, res)
                    self._auto_sets(ws, cd, res)
                    st.session_state[CU.key(ws, "de_pick")] = res.label
                st.rerun()

    def _untested(self, ws, cd) -> None:
        """Comparisons with a single sample in a group: fold changes, clearly marked as not tested. They are kept
        apart from the tested ones, so that no other page takes them for a result."""
        store = CU.store(ws, "cfc")
        if not store:
            return
        st.subheader("Fold changes, not tested")
        names = list(store)
        name = st.selectbox("Comparison without replicates", names, index=len(names) - 1, key=CU.key(ws, "fc_pick"))
        res = store[name]
        s = res.settings
        st.warning(" ".join(res.log) + " A large fold change here can be chance or a difference in quality between two "
                   "samples: repeat it with replicates before you rely on it.", icon=":material/warning:")
        k = CU.key(ws, "fc", name)
        t = peak_de_table(cd, res)
        t = t.drop(columns=[c for c in ("pvalue", "padj", "lfcSE", "stat", "log2FoldChange_shrunk") if c in t])
        n = st.number_input("Label the largest changes", 0, 100, 10, key=f"{k}_n")
        title = f"{s.target} vs {s.reference}"
        d = res.table.assign(gene_name=t["gene_name"])
        if "nearest_gene" in t:
            ng = t["nearest_gene"].fillna("").astype(str)
            d["gene_name"] = ng.where(ng != "", t["gene_name"])
        ui.figure(ws, f"{k}_ma", P.untested_ma(d, title, int(n)), lambda: S.untested_ma(d, title, int(n)),
                  section=SECTION, title=f"Fold changes (not tested): {title}")
        picked = ui.gene_table(t, f"{k}_tbl", title=f"{len(t):,} peaks, largest change first", column_config=NUM,
                               search_cols=("nearest_gene", "gene_name"), what="peaks",
                               download_name=f"fold changes not tested {title}")
        CU.browser_buttons(cd, picked, f"{k}_gb")
        if st.button("Delete", key=f"{k}_del", icon=":material/delete:"):
            del store[name]
            st.rerun()
        st.divider()

    @staticmethod
    def _shift_note(cd, res: DEResult) -> None:
        """Warn when the typical peak differs between the groups per mapped read: normalisation then decides."""
        s = res.settings
        col = cd.samples[s.factor].astype(str) if s.factor in cd.samples.columns else cd.groups().astype(str)
        d = C.global_shift(cd, list(col.index[col == s.reference]), list(col.index[col == s.target]))
        norm = C.norm_of(cd, getattr(s, "norm", ""))
        if d is None or abs(d) < np.log2(1.5) or norm == "spikein":
            return
        more, less = (s.target, s.reference) if d > 0 else (s.reference, s.target)
        st.warning(f"The typical peak has {2 ** abs(d):.1f}x more reads per mapped read in {more} than in {less}. "
                   "Either the signal really changed almost everywhere, or the samples differ in signal-to-noise. "
                   + ("This comparison is normalised by reads in peaks, which removes the difference: compare it with "
                      "*Library size* above." if norm == "peaks" else "This comparison is normalised by library size, "
                      "which keeps the difference: compare it with *Reads in peaks* above.")
                   + " Only spike-in reads can tell which is right.", icon=":material/balance:")

    @staticmethod
    def _auto_sets(ws, cd, res: DEResult) -> None:
        up_w, down_w, _ = WORD.get(ws.assay, WORD["chip"])
        sig = res.significant()
        s = res.settings
        for word, part in ((up_w, sig[sig["log2FoldChange"] > 0]), (down_w, sig[sig["log2FoldChange"] < 0])):
            if len(part):
                CU.save_peak_set(ws, f"{word} in {s.target} vs {s.reference}", cd.consensus.loc[part.index],
                                 f"differential {res.label} {word}")

    @staticmethod
    def _peaks_of(cd, table: pd.DataFrame, genes: list[str]) -> list[str]:
        """Peak IDs for typed / listed items: peak IDs themselves, or every peak whose nearest gene is named."""
        want = {str(g).upper() for g in genes}
        ids = [i for i in table.index if str(i).upper() in want]
        if "nearest_gene" in table.columns:
            ng = table["nearest_gene"].fillna("").astype(str).str.upper()
            ids += list(table.index[ng.isin(want)])
        return list(dict.fromkeys(ids))

    def _scatter(self, ws, cd, res: DEResult, table, plot_tbl, kind: str, tab: str, k: str) -> None:
        """Volcano / MA with the same options as RNA-seq: top labels, typed labels, highlights from gene lists
        (peaks near those genes) and peak sets, label / fade options, appearance and export (via ui.figure)."""
        from labseq.analysis.genelists import parse_genes

        s = res.settings
        kk = f"{k}_{kind}"
        tk = f"{kk}_tbl"
        picks = ui.table_picks(tk)
        nearest = table["nearest_gene"] if "nearest_gene" in table.columns else pd.Series(dtype=str)
        gene_names = pd.Series(nearest.dropna().astype(str).unique(), index=nearest.dropna().astype(str).unique())
        plot_area, box, side = ui.plot_with_settings(kk)
        with box:
            c = ui.opt_cols([1, 3, 1], side)
            n_lab = c[0].number_input("Label top peaks", 0, 200, 10 if kind == "volcano" else 0, key=f"{kk}_n",
                                      help="The most significant peaks (by p-value).")
            lab_key = f"{kk}_labels"
            ui.label_box(lab_key, "Also label (genes or peak IDs)", c[1])
            shrunk = "log2FoldChange_shrunk" in res.table
            col = c[2].selectbox("Fold change", ["log2FoldChange", "log2FoldChange_shrunk"] if shrunk
                                 else ["log2FoldChange"], key=f"{kk}_col",
                                 format_func=lambda x: "Shrunk" if x.endswith("shrunk") else "Raw (MLE)")
            lists = ui.gene_list_input(ws, f"{kk}_hl", gene_names, "Highlight peaks near genes",
                                       help="Genes (symbols); every peak whose nearest gene is listed is highlighted.")
            sets_all = CU.peak_sets(ws, include_all=False)
            psets = st.multiselect("Highlight peak sets", list(sets_all), key=f"{kk}_psets",
                                   help="Saved peak sets (e.g. peaks with a motif, peaks of one group).")
            c = ui.opt_cols(3, side)
            lab_hl = c[0].toggle("Label highlighted peaks", True, key=f"{kk}_labhl",
                                 help="Up to 200 peaks are labelled. First pick peaks to highlight.",
                                 disabled=not (lists or psets or picks))
            dim = c[1].toggle("Fade other peaks", False, key=f"{kk}_dim", disabled=not (lists or psets or picks))
            short = c[2].toggle("Short labels (gene only)", True, key=f"{kk}_short",
                                help="Label with the nearest gene instead of 'gene (peak ID)'.")
        highlight: dict[str, list[str]] = {}
        for name, genes in (lists or {}).items():
            ids = self._peaks_of(cd, table, genes)
            if ids:
                highlight[name] = ids
        for name in psets:
            reg = sets_all[name]
            ids = [i for i in reg.index if i in plot_tbl.index]
            if not ids and len(reg):  # a set from another source: match by overlap with consensus peaks
                from labseq.analysis import integrate as IG

                ids = list(dict.fromkeys(IG.overlaps(cd.consensus, reg)["a"]))
            if ids:
                highlight[name] = ids
        if picks:
            highlight["Picked in table"] = picks
        typed = parse_genes(st.session_state.get(lab_key, "") or "")
        labels = self._peaks_of(cd, table, typed) + picks
        d = plot_tbl.copy()
        if short and "nearest_gene" in d.columns:
            ng = d["nearest_gene"].fillna("").astype(str)
            d["gene_name"] = ng.where(ng != "", d.index.to_series().astype(str))
        title = f"{s.target} vs {s.reference}"
        args = dict(alpha=s.alpha, lfc=s.lfc_threshold, title=title if kind == "volcano" else f"MA: {title}",
                    n_labels=int(n_lab), labels=labels, highlight=highlight or None, label_highlight=lab_hl,
                    dim_others=dim, column=col if col in d.columns else "log2FoldChange")
        if args["column"] not in d.columns and col in res.table.columns:
            d[col] = res.table[col]
            args["column"] = col
        fi, fs = (P.volcano, S.volcano) if kind == "volcano" else (P.ma_plot, S.ma_plot)
        with plot_area:
            ev = ui.figure(ws, kk, fi(d, **args), lambda: fs(d, **args), section=SECTION, title=f"{tab}: {title}",
                           select=True, caption=P.extreme_fc_note(d[args["column"]]))
        sel = P.selected_gene_ids(ev)
        if sel:
            with st.container(border=True):
                genes = sorted({str(nearest.get(i, "")) for i in sel} - {"", "nan"})
                st.write(f"**{len(sel)} peaks picked** near " + ", ".join(genes[:25]) + ("…" if len(genes) > 25
                                                                                          else ""))
                CU.browser_buttons(cd, sel, f"{kk}_sel")
                CU.save_set_button(ws, cd.consensus.loc[[i for i in sel if i in cd.consensus.index]],
                                   f"Picked on {kind}", f"{kk}_selsave", "picked")
                c = st.columns([2, 1, 1])
                nm = c[0].text_input("Gene list name", f"Genes near picked peaks {len(ws.store('genelists')) + 1}",
                                     key=f"{kk}_glname", label_visibility="collapsed")
                if c[1].button("Save nearest genes as list", key=f"{kk}_glsave", icon=":material/bookmark_add:",
                               width="stretch", disabled=not genes):
                    used = ui.save_gene_list(ws, nm, genes, "peaks picked on a plot")
                    st.toast(f"Saved '{used}' ({len(genes)} genes)")
                c[2].button("Label these", key=f"{kk}_sellab", icon=":material/label:", width="stretch",
                            on_click=ui._add_labels, args=(lab_key, genes or sel))
        else:
            st.caption("Tip: click a point, or use the box / lasso tool in the plot's toolbar, to pick peaks. You "
                       "can label them, open them in the genome browser or save them as a peak set or gene list.")
        picked = ui.gene_table(table, tk, title="Peaks (click to label and open)", column_config=NUM,
                               search_cols=("nearest_gene", "gene_name"), what="peaks",
                               download_name=f"differential peaks {res.label}")
        CU.browser_buttons(cd, picked, f"{tk}_gb")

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
        trust.badge(res, "peaks", cd, key=CU.key(ws, "de", res.label))
        self._shift_note(cd, res)
        with st.expander("Details", icon=":material/notes:"):
            for line in res.log:
                st.write("- " + line)
        ui.analysis_code(CU.key(ws, "code", res.label), lambda: codegen.deseq(
            res, cd.counts, "peaks", C.size_factors(cd, getattr(s, "norm", ""))))
        table = peak_de_table(cd, res)
        plot_tbl = table.copy()
        plot_tbl["padj"] = res.table["padj"]
        plot_tbl["pvalue"] = res.table["pvalue"]
        names = ["Volcano", "MA plot", "Peak table", "Genome view"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        k = CU.key(ws, "de", res.label)
        for kind, tab in (("volcano", "Volcano"), ("ma", "MA plot")):
            with tabs[tab], ui.guarded(tab):
                self._scatter(ws, cd, res, table, plot_tbl, kind, tab, k)
        with tabs["Peak table"], ui.guarded("Peak table"):
            sig_only = st.toggle("Significant only", True, key=f"{k}_sigonly")
            t = table.assign(note=trust.row_notes(res))
            t = t.loc[res.significant().index] if sig_only else t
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
