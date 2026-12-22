"""Quality control for ChIP-seq / CUT&RUN / ATAC-seq: FRiP, peak numbers, fragment sizes, TSS enrichment,
PCA and correlation on consensus peak counts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import peaks as PK
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Chromatin QC"


class ChromQC(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Quality control: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        ws.ui[f"visited_chrom_qc_{ws.assay}"] = True
        groups = cd.groups().to_dict()
        names = ["Summary", "Fragment sizes", "TSS enrichment", "PCA", "Correlation", "Peak widths"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        with tabs["Summary"], ui.guarded("Summary"):
            self._summary(ws, cd, groups)
        with tabs["Fragment sizes"], ui.guarded("Fragment sizes"):
            self._fragments(ws, cd, groups)
        with tabs["TSS enrichment"], ui.guarded("TSS enrichment"):
            self._tss(ws, cd, groups)
        with tabs["PCA"], ui.guarded("PCA"):
            self._pca(ws, cd)
        with tabs["Correlation"], ui.guarded("Correlation"):
            self._corr(ws, cd)
        with tabs["Peak widths"], ui.guarded("Peak widths"):
            if not cd.peaks:
                ui.note("No peak files are loaded, so there are no peak numbers to show. Add the peak file of each sample (.narrowPeak, .broadPeak, .bed) on the Import page.")
            else:
                ui.figure(ws, CU.key(ws, "widths"), CP.peak_widths(cd.peaks, groups),
                          lambda: CP.s_peak_widths(cd.peaks, groups), section=SECTION, title="Peak widths")
                st.caption("Narrow peaks (a few hundred bp) are typical of transcription factors and ATAC-seq; "
                           "broad marks such as H3K27me3 or H3K36me3 give domains of several kb.")

    # --------------------------------------------------------------------------
    def _tss_scores(self, ws, cd) -> dict:
        ck = f"chrom_{CU.dsid(ws)}_tss"
        if ck not in ws.cache:
            from labseq.analysis import signal as SG

            out = {}
            g = cd.genes.tss(protein_coding_only=True)
            with st.spinner("Computing TSS enrichment from the bigWigs…"):
                for s in cd.sample_names:
                    if s in cd.bigwigs:
                        try:
                            out[s] = SG.tss_enrichment(cd.bigwigs[s], g)
                        except Exception as e:  # noqa: BLE001 - a broken file must not break the page
                            out[s] = (float("nan"), None)
                            cd.log.append(f"TSS enrichment failed for {s}: {e}")
            ws.cache[ck] = out
        return ws.cache[ck]

    def _fragments(self, ws: Workspace, cd, groups: dict) -> None:
        """Picard insert-size reports when present; otherwise computed from the indexed BAM files."""
        from labseq.analysis import bam as BM

        ins = dict(cd.insert_sizes or {})
        example = str(cd.source or "").startswith("Example")
        source = "read pairs on chromosome 11 (ENCODE alignments)" if example else "Picard insert-size reports"
        if not ins:
            bams = dict(getattr(cd, "bams", {}) or {})
            if not bams:
                ui.note("Fragment lengths are not part of the loaded files. They need **paired-end** sequencing, and "
                        "one of these: the results folder of nf-core/atacseq, chipseq or cutandrun (with its "
                        "`*insert_size_metrics*` files), or indexed BAM files (.bam with the .bai next to it), "
                        "from which they are computed here. Add them on the Import page.")
                return
            ck = CU.key(ws, "frag_from_bam")
            done = ws.cache.get(ck, {})
            todo = [s_ for s_ in bams if s_ not in done]
            if todo:
                st.caption(f"No Picard reports: fragment sizes can be computed from the {len(bams)} indexed BAM "
                           "files (about 300,000 read pairs sampled across the genome per sample).")
                if st.button("Compute from the BAM files", type="primary", icon=":material/play_arrow:",
                             key=CU.key(ws, "frag_bam_go")):
                    errs = {}

                    def _run(paths):
                        out = {}
                        for s_, p_ in paths.items():
                            try:
                                out[s_] = BM.fragment_sizes(p_)
                            except Exception as e:  # noqa: BLE001
                                errs[s_] = str(e)
                        return out

                    done = {**done, **ui.long_task("Reading fragment lengths from the BAM files", _run,
                                                   {s_: bams[s_] for s_ in todo}, estimate=4 * len(todo))}
                    ws.cache[ck] = done
                    for s_, e in errs.items():
                        st.warning(f"{s_}: {e}", icon=":material/warning:")
            if not done:
                return
            ins = done
            source = "computed from the BAM files (sampled read pairs)"
        st.caption(CU.HELP["nfr"] + f" Source: {source}.")
        c = st.columns(3)
        mx = c[0].number_input("Up to (bp)", 200, 2000, 800, 100, key=CU.key(ws, "frag_max"))
        log = c[1].toggle("Log scale", False, key=CU.key(ws, "frag_log"))
        ui.figure(ws, CU.key(ws, "fragsizes"), CP.fragment_sizes(ins, groups, mx, log),
                  lambda: CP.s_fragment_sizes(ins, groups, mx, log), section=SECTION, title="Fragment sizes")

    def _summary(self, ws, cd, groups) -> None:
        rows = []
        stats = PK.peak_stats(cd.peaks) if cd.peaks else pd.DataFrame()
        tss = self._tss_scores(ws, cd) if cd.genes is not None and cd.bigwigs else {}
        for s in cd.sample_names:
            r = {"sample": s, "group": groups.get(s, "")}
            if s in stats.index:
                r["peaks"] = int(stats.loc[s, "peaks"])
                r["median width (bp)"] = stats.loc[s, "median_width"]
            if cd.frip is not None and s in cd.frip.index:
                r["FRiP"] = float(cd.frip[s])
            elif cd.counts is not None and s in cd.counts.columns:
                r["reads in consensus peaks"] = int(cd.counts[s].sum())
            if s in tss:
                r["TSS enrichment"] = tss[s][0]
            rows.append(r)
        t = pd.DataFrame(rows).set_index("sample")
        if "FRiP" in t:
            t["FRiP check"] = [CU.badge(v, "frip", ws.assay).split("[")[1].rstrip("]") for v in t["FRiP"]]
        if "TSS enrichment" in t:
            t["TSS check"] = [CU.badge(v, "tss", ws.assay, CU.is_mouse(cd)).split("[")[1].rstrip("]") for v in t["TSS enrichment"]]
        st.dataframe(t, width="stretch", column_config={
            "FRiP": st.column_config.ProgressColumn("Fraction of reads in peaks (FRiP)", format="%.3f", min_value=0,
                                                    max_value=1, help=CU.HELP["frip"]),
            "TSS enrichment": st.column_config.NumberColumn(format="%.1f", help=CU.HELP["tss"]),
            "median width (bp)": st.column_config.NumberColumn(format="%.0f")})
        cols = st.columns(2)
        if "FRiP" in t:
            lo = t[t["FRiP check"] == "low"]
            msg = ("All samples pass." if lo.empty else f"Low FRiP: {', '.join(lo.index)}. Few fragments fall "
                   "in peaks: weak enrichment or over-sequenced background.")
            cols[0].markdown(f"**FRiP** {CU.badge(float(t['FRiP'].min()), 'frip', ws.assay)}  \n{msg}")
            st.caption(CU.HELP["frip"])
        if "TSS enrichment" in t:
            mn = float(np.nanmin(t["TSS enrichment"])) if t["TSS enrichment"].notna().any() else float("nan")
            cols[1].markdown(f"**TSS enrichment** {CU.badge(mn, 'tss', ws.assay, CU.is_mouse(cd))}  \nLowest: {mn:.1f}")
            good, ok = CU.limits("tss", ws.assay, CU.is_mouse(cd))
            cols[1].caption(f"Good from {good:g}, acceptable from {ok:g}"
                            + (f" (ENCODE, {'mouse' if CU.is_mouse(cd) else 'human'})" if ws.assay == "atac" else "")
                            + ". This is a guide, not a pass mark: the value depends on the gene list, and small, "
                            "gene-dense genomes such as yeast give much lower ones.")
        elif cd.genes is None or not cd.bigwigs:
            cols[1].caption("TSS enrichment needs bigWigs and gene models (GTF).")
        if "peaks" in t:
            stats_df = t[["peaks"]].astype(float)
            ui.figure(ws, CU.key(ws, "npeaks"), P.qc_metric(stats_df, "peaks", cd.groups(), "Peaks per sample"),
                      lambda: S.qc_metric(stats_df, "peaks", cd.groups(), "Peaks per sample"), section=SECTION,
                      title="Peaks per sample")
        if "FRiP" in t:
            fr = t[["FRiP"]]
            ui.figure(ws, CU.key(ws, "frip"), P.qc_metric(fr, "FRiP", cd.groups(), "FRiP"),
                      lambda: S.qc_metric(fr, "FRiP", cd.groups(), "FRiP"), section=SECTION,
                      title="Fraction of reads in peaks")
        ui.table_download(t, f"{ws.assay} QC summary", CU.key(ws, "qc_tbl"))

    def _tss(self, ws, cd, groups) -> None:
        if cd.genes is None or not cd.bigwigs:
            ui.note("TSS enrichment needs bigWig files and gene models (GTF). Add them on the Import page.")
            return
        st.caption(CU.HELP["tss"])
        tss = self._tss_scores(ws, cd)
        prof = {s: v[1] for s, v in tss.items() if v[1] is not None}
        if not prof:
            st.info("No sample's bigWig matched the chromosome names of the GTF (e.g. 'chr1' vs '1').",
                    icon=":material/info:")
            return
        ui.figure(ws, CU.key(ws, "tssprof"), CP.tss_profiles(prof, 2000, groups),
                  lambda: CP.s_tss_profiles(prof, 2000, groups), section=SECTION, title="TSS enrichment")

    def _values(self, ws, cd):
        from labseq.analysis.qc import vst

        ck = f"chrom_{CU.dsid(ws)}_vst"
        if ck not in ws.cache:
            c = cd.counts
            c = c[c.sum(axis=1) >= 10]
            ws.cache[ck] = vst(c) if len(c) >= 50 else np.log2(c / c.sum() * 1e6 + 1)
        return ws.cache[ck]

    def _pca(self, ws, cd) -> None:
        from labseq.analysis.qc import pca

        if cd.counts is None or cd.counts.shape[1] < 3:
            ui.note("PCA needs read counts per peak for at least 3 samples: add the consensus count table or bigWig files on the Import page.")
            return
        vals = self._values(ws, cd)
        c = st.columns(4)
        n_top = c[0].number_input("Most variable peaks", 100, 50000, min(2000, len(vals)), 100,
                                  key=CU.key(ws, "pca_n"))
        facs = cd.factor_columns() or ["group"]
        color_by = c[1].selectbox("Colour by", facs, key=CU.key(ws, "pca_col"))
        res = pca(vals, n_top=int(n_top), n_components=min(5, vals.shape[1]))
        pcs = list(res.scores.columns)
        x = c[2].selectbox("x", pcs, 0, key=CU.key(ws, "pca_x"))
        y = c[3].selectbox("y", pcs, 1 if len(pcs) > 1 else 0, key=CU.key(ws, "pca_y"))
        samples = cd.samples.copy()
        if color_by not in samples.columns:
            samples[color_by] = cd.groups()
        ui.figure(ws, CU.key(ws, "pca"), P.pca(res.scores, res.variance_ratio, samples, color_by, None, x, y, True),
                  lambda: S.pca(res.scores, res.variance_ratio, samples, color_by, None, x, y, True), section=SECTION,
                  title="PCA of peak counts", caption="Variance-stabilised counts of the most variable consensus "
                                                      "peaks. Replicates should sit together.")

    def _corr(self, ws, cd) -> None:
        from labseq.analysis.qc import sample_correlation

        if cd.counts is None or cd.counts.shape[1] < 2:
            st.info("The correlation heatmap needs read counts per peak for at least 2 samples: add the consensus count table or bigWig files on the Import page.",
                    icon=":material/info:")
            return
        vals = self._values(ws, cd)
        meth = st.radio("Correlation", ["pearson", "spearman"], horizontal=True, key=CU.key(ws, "corr_m"))
        corr = sample_correlation(vals, n_top=min(5000, len(vals)), method=meth)
        samples = cd.samples
        ann = [c for c in cd.factor_columns()][:2] or None
        ui.figure(ws, CU.key(ws, "corr"), P.correlation_heatmap(corr, samples, ann),
                  lambda: S.correlation_heatmap(corr, samples, ann), section=SECTION, title="Sample correlation")


MODULE = ChromQC(
    id="chrom_qc",
    name="Quality control",
    category="Quality control",
    description="FRiP, peaks per sample, fragment sizes, TSS enrichment, PCA and correlation of peak counts.",
    icon=":material/fact_check:",
    requires=("chrom",),
    order=10,
    assays=CHROM_ASSAYS,
)
