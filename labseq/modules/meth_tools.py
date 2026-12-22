"""Methylation-specific tools: UMR / LMR / PMD segmentation, heterogeneity (entropy), the mouse epigenetic clock
and the imprinting control regions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import meth_plots as MP
from labseq import ui
from labseq.analysis import methtools as T
from labseq.core import methylation as ME
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_diff as MD
from labseq.modules import meth_import as MI
from labseq.modules.meth_regions import _mark_pick

SECTION = "Methylation tools"


class MethTools(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Methylation tools")
        md = MI.needs(ws)
        if md is None:
            return
        names = ["UMRs, LMRs & PMDs", "Heterogeneity", "Epigenetic age", "Imprinting"]
        tabs = ui.tabs(names, key="mtool_tabs")
        for t, n, fn in zip(tabs, names, (self._segments, self._entropy, self._clock, self._imprinting), strict=True):
            with t, ui.guarded(n):
                fn(ws, md)

    # ------------------------------------------------------------------ segmentation
    def _segments(self, ws, md: ME.MethData) -> None:
        st.caption("MethylSeekR-style segmentation (Burger et al. 2013). **UMRs**: unmethylated, CpG-rich regions "
                   "(mostly promoters / CpG islands). **LMRs**: low-methylated, CpG-poor regions (mostly active "
                   "enhancers, bound by transcription factors). **PMDs**: long partially methylated domains "
                   "(cultured cells, cancer, placenta; rare in normal tissues).")
        groups = list(dict.fromkeys(md.samples["group"].astype(str)))
        c = st.columns([2, 1, 1, 1, 1])
        with c[0]:
            mark = _mark_pick(md, "mtool_seg_mark")
        low = c[1].number_input("Low below (%)", 10, 80, 50, 5, key="mtool_seg_low")
        umr = c[2].number_input("UMR: CpGs more than", 5, 100, 30, 5, key="mtool_seg_umr",
                                help="Segments with more CpGs are UMRs, fewer are LMRs (MethylSeekR uses the CpG "
                                     "count where the two populations separate, about 30 in mammals).")
        min_cpg = c[3].number_input("CpGs at least", 3, 20, 4, key="mtool_seg_mincpg")
        min_cov = c[4].number_input("Reads at least", 1, 50, 5, key="mtool_seg_cov")
        stt = T.SegmentSettings(min_cov=int(min_cov), low=low / 100, min_cpg=int(min_cpg), umr_cpg=int(umr))
        ck = f"chrom_{ws.dataset_id()}_seg_{mark}_{low}_{umr}_{min_cpg}_{min_cov}"
        if ck not in ws.cache:
            seg = {}
            for g in groups:
                smp = T.group_samples(md, mark, g)
                if smp:
                    seg[g] = T.segments(md, mark, smp, stt)
            ws.cache[ck] = seg
        seg = ws.cache[ck]
        if not seg:
            ui.problem("There are no samples of this mark: pick the other mark, or check the marks in the sample sheet on the Import page.", what="No data")
            return
        cnt = T.segment_counts(seg)
        c = st.columns(2)
        with c[0]:
            long = cnt.reset_index(names="type").melt(id_vars="type", var_name="group", value_name="segments")
            ui.figure(ws, f"mtool_seg_n_{mark}", MP.grouped_bars(long, "type", "segments", "group",
                                                                 "UMRs, LMRs and PMDs per group", "segments"),
                      lambda: MP.s_grouped_bars(long, "type", "segments", "group", "UMRs, LMRs and PMDs per group",
                                                "segments"), section=SECTION, title="Segments per group")
        g = st.selectbox("Group", list(seg), key="mtool_seg_g")
        d = seg[g]
        if len(d):
            dd = d.copy()
            dd["region"] = (dd["chrom"].astype(str) + ":" + dd["start"].astype(int).map("{:,}".format) + "-"
                            + dd["end"].astype(int).map("{:,}".format))
            dd["length (kb)"] = (dd["end"] - dd["start"]) / 1000
            ui.scatter_toolkit(
                ws, f"mtool_seg_sc_{mark}_{ui.slug(g)}", dd, "n_cpg", "meth", title=f"Segments: {g}",
                xlab="CpGs in the segment", ylab="mean % methylation", name="region",
                colors={"Segment type": "type"}, numeric={"Length (kb)": ("length (kb)", False)},
                cutoffs=[("x", umr, f"UMR | LMR ({umr} CpGs)")], log_x=True,
                top_by={"most CpGs": ("n_cpg", True), "longest": ("length (kb)", True)}, section=SECTION,
                what="segments",
                caption="As MethylSeekR's plot: LMRs (few CpGs, intermediate) and UMRs (many CpGs, near 0 %) "
                        "form two clouds.")
        if len(groups) >= 2:
            st.markdown("**Gained and lost LMRs / UMRs** (segments in one group with no overlapping segment of the "
                        "same type in the other)")
            a, b = groups[0], groups[1]
            rows = []
            from labseq.analysis.methylation import overlaps_any

            for typ in ("UMR", "LMR"):
                sa, sb = seg[a][seg[a]["type"] == typ], seg[b][seg[b]["type"] == typ]
                rows.append({"type": typ, f"only in {a}": int((~overlaps_any(sa, sb)).sum()) if len(sa) else 0,
                             f"only in {b}": int((~overlaps_any(sb, sa)).sum()) if len(sb) else 0,
                             "in both": int(overlaps_any(sa, sb).sum()) if len(sa) else 0})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        c = st.columns([2, 1, 1])
        typ = c[0].multiselect("Save", ["UMR", "LMR", "PMD"], default=["LMR"], key="mtool_seg_save_t")
        sel = d[d["type"].isin(typ)]
        if c[1].button(f"Save as regions ({len(sel):,})", key="mtool_seg_save", icon=":material/bookmark_add:",
                       disabled=not len(sel)):
            from labseq import chromui as CU

            nm = CU.save_peak_set(ws, f"{'+'.join(typ)}: {g}", sel[["chrom", "start", "end"]], source="segmentation")
            st.toast(f"Saved '{nm}' (for profiles, motifs, Integrate).", icon=":material/bookmark_added:")
        with c[2]:
            ui.table_download(d, f"segments {g}", "mtool_seg_tbl")
        if (d["type"] == "PMD").sum() == 0:
            st.caption("No PMDs found: expected for most normal tissues.")

    # ------------------------------------------------------------------ heterogeneity
    def _entropy(self, ws, md: ME.MethData) -> None:
        st.caption("How mixed the cells are at each CpG: 0 when every cell agrees (0 % or 100 %), 1 when half are "
                   "methylated. High values point to mixed cell types, allele-specific methylation or changing "
                   "regions. Read-level measures (discordant reads) are on the **Locus view** page when BAM files "
                   "are loaded.")
        c = st.columns([2, 1])
        with c[0]:
            mark = _mark_pick(md, "mtool_ent_mark")
        min_cov = c[1].number_input("Reads at least", 5, 100, 10, key="mtool_ent_cov")
        h = T.entropy_hist(md, mark, int(min_cov))
        groups = md.samples["group"].astype(str)
        ui.figure(ws, f"mtool_ent_hist_{mark}", MP.lines_by_sample(h, "CpG entropy per sample", "entropy",
                                                                   "% of CpGs", groups),
                  lambda: MP.s_lines_by_sample(h, "CpG entropy per sample", "entropy", "% of CpGs", groups),
                  section=SECTION, title="CpG entropy")
        choices = MD.region_choices(ws, md)
        kinds = st.multiselect("By region type", list(choices), default=[k for k in ("promoters", "cgi", "shores",
                                                                                      "bodies") if k in choices],
                               format_func=choices.get, key="mtool_ent_kinds")
        levels = {}
        for k in kinds:
            reg = MD.get_regions(ws, md, k)
            lev = T.heterogeneity(md, reg, mark, int(min_cov)) * 100
            if lev.notna().any().any():
                levels[choices[k].split(" (")[0]] = lev
        if levels:
            yl = "Heterogeneity (mean CpG entropy × 100)"
            ui.figure(ws, f"mtool_ent_box_{mark}", MP.region_boxes(levels, groups, "Heterogeneity by region type",
                                                                   yl),
                      lambda: MP.s_region_boxes(levels, groups, "Heterogeneity by region type", yl), section=SECTION,
                      title="Heterogeneity by region type",
                      caption="Mean CpG entropy per region × 100 (y axis reads 0-100).")

    # ------------------------------------------------------------------ clock
    def _clock(self, ws, md: ME.MethData) -> None:
        st.caption(f"{T.CLOCK_NAME}: 582 CpGs, trained on bisulfite data of many tissues, C57BL/6 mice from birth "
                   "to old age; gives months. **Caveats**: built for mouse (mm10) and bisulfite / EM-seq "
                   "total methylation; embryos and cultured cells sit outside its training range; it needs most of "
                   "its CpGs covered, so reduced or targeted data (RRBS, panels) and partial genomes give unreliable "
                   "values.")
        mark = "total" if "total" in md.marks() else md.marks()[0]
        try:
            res, info = T.clock(md, mark)
        except Exception as e:  # noqa: BLE001
            ui.problem(e, what="The clock can't be used here")
            return
        cov = info["covered_any"] / info["n"]
        if cov < 0.1:
            ui.problem(f"Only {info['covered_any']} of the clock's {info['n']} CpGs are in these data, too few for an "
                       "age estimate. This happens with partial genomes (like the example, one piece of chromosome "
                       "11), RRBS or other genome builds.", what="Too few clock CpGs")
            st.dataframe(res, width="stretch")
            return
        if cov < 0.5:
            st.warning(f"Only {cov * 100:.0f} % of the clock CpGs are covered: treat the ages as rough.")
        ui.figure(ws, "mtool_clock", MP.qc_bars(res.assign(mark=mark), "age (months)", "Epigenetic age",
                                               None, "months"),
                  lambda: MP.s_qc_bars(res.assign(mark=mark), "age (months)", "Epigenetic age", None, "months"),
                  section=SECTION, title="Epigenetic age")
        st.dataframe(res.round(1), width="stretch")

    # ------------------------------------------------------------------ imprinting
    def _imprinting(self, ws, md: ME.MethData) -> None:
        st.caption("Germline-imprinted DMRs (imprinting control regions) are methylated on one parental allele only, "
                   "so normal somatic tissue reads about 50 %. Values near 0 % or 100 % point to loss of "
                   "imprinting (e.g. in Zfp57 / Trim28 / Dnmt mutants), uniparental cells or contamination. "
                   "Positions are placed from the gene models (± 1 kb), so check outliers in the genome browser.")
        mark = "total" if "total" in md.marks() else md.marks()[0]
        try:
            lev, missing = T.icr_levels(md, mark)
        except Exception as e:  # noqa: BLE001
            ui.problem(e, what="No gene models")
            return
        samples = [c for c in lev.columns if c in md.samples.index]
        have = lev[samples].notna().any(axis=1) if len(lev) else pd.Series(dtype=bool)
        if not len(lev) or not have.any():
            ui.problem("None of the imprinting control regions is covered by these data (the example covers only a "
                       "piece of chromosome 11, which has none of them).", what="No imprinted regions covered")
            return
        long = lev.loc[have, samples].reset_index(names="ICR").melt(id_vars="ICR", var_name="sample", value_name="pct")
        long["group"] = long["sample"].map(md.samples["group"].astype(str))
        g = long.groupby(["ICR", "group"], as_index=False)["pct"].mean()
        ui.figure(ws, "mtool_icr", MP.grouped_bars(g, "ICR", "pct", "group", "Imprinting control regions",
                                                   "% methylation", band=(35, 65)),
                  lambda: MP.s_grouped_bars(g, "ICR", "pct", "group", "Imprinting control regions", "% methylation",
                                            band=(35, 65)), section=SECTION, title="Imprinting control regions",
                  caption="Grey band: 35-65 %, the range expected with one methylated allele.")
        show = lev.loc[have, ["chrom", "start", "end", "gene_name", "methylated allele", *samples]]
        st.dataframe(show.round(1), width="stretch")
        if missing:
            st.caption("Not in the gene models: " + ", ".join(missing))


MODULE = MethTools(
    id="meth_tools",
    name="Methylation tools",
    category="Annotation & signal",
    description="UMRs, LMRs and PMDs (MethylSeekR-style), CpG heterogeneity, the mouse epigenetic clock and the "
                "imprinting control regions.",
    icon=":material/construction:",
    requires=("meth",),
    order=35,
    assays=("meth",),
)
