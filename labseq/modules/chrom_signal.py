"""deepTools-style profile plots and heatmaps from bigWigs around TSSs, gene bodies or any peak set, with k-means
clusters that can be saved as peak sets."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import chrom_plots as CP
from labseq import chromui as CU
from labseq import ui
from labseq.analysis import signal as SG
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Signal profiles"
TSS = "Transcription start sites (all genes)"
BODIES = "Gene bodies (scaled)"


class ChromSignal(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Signal profiles and heatmaps: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        k = CU.key(ws, "sig")
        sets = CU.peak_sets(ws)
        options = list(sets) + ([TSS, BODIES] if cd.genes is not None else [])
        plot_area, box, side = ui.plot_with_settings(k)
        with box:
            where = st.selectbox("Regions", options, key=f"{k}_where",
                                 help="Any saved peak set (e.g. peaks gained in one group), all consensus peaks, "
                                      "or the genes' TSSs / bodies.")
            samples = st.multiselect("Samples (bigWigs)", list(cd.bigwigs), default=[
                s for s in cd.sample_names if s in cd.bigwigs] or list(cd.bigwigs)[:4], key=f"{k}_samples")
            c = ui.opt_cols(3, side)
            up = c[0].number_input("Upstream (bp)", 200, 20000, 2000, 500, key=f"{k}_up")
            dn = c[1].number_input("Downstream (bp)", 200, 20000, 2000, 500, key=f"{k}_dn")
            bs = c[2].number_input("Bin (bp)", 10, 1000, 50, 10, key=f"{k}_bs")
            c = ui.opt_cols(3, side)
            ref = c[0].selectbox("Centre on", ["center", "summit", "start", "end"], key=f"{k}_ref",
                                 disabled=where in (TSS, BODIES),
                                 help="Peak centre or summit; start / end follow the strand for genes.")
            kclu = c[1].number_input("k-means clusters", 0, 8, 0, key=f"{k}_k",
                                     help="Group regions with similar signal (deepTools --kmeans). 0 = none.")
            maxr = c[2].number_input("At most regions", 200, 30000, 5000, 500, key=f"{k}_max",
                                     help="A random subset above this, to keep it quick.")
            by_group = st.toggle("Profile: mean per group", False, key=f"{k}_bygroup")
        if not samples:
            plot_area.info("Pick at least one sample with a bigWig.", icon=":material/info:")
            return
        if where == TSS:
            g = cd.genes.tss(True)
            regions = pd.DataFrame({"chrom": g["chrom"], "start": g["tss"], "end": g["tss"] + 1,
                                    "strand": g["strand"], "nearest_gene": g["gene_name"]})
            ref_pt, mode = "start", "reference-point"
        elif where == BODIES:
            g = cd.genes.tss(True)
            regions = pd.DataFrame({"chrom": g["chrom"], "start": g["start"], "end": g["end"], "strand": g["strand"],
                                    "nearest_gene": g["gene_name"]})
            ref_pt, mode = "start", "scale-regions"
        else:
            regions = sets[where]
            ref_pt, mode = ref, "reference-point"
        missing = set(regions["chrom"].astype(str).unique()) - set().union(
            *[set(SG.chroms(cd.bigwigs[s])) for s in samples])
        if missing and len(missing) == regions["chrom"].nunique():
            plot_area.info("None of these regions' chromosomes are in the bigWigs (e.g. 'chr1' vs '1'). Check that "
                           "the peaks, GTF and bigWigs use the same genome.", icon=":material/info:")
            return
        ck = ("chrom_sig", CU.dsid(ws), where, len(regions), tuple(samples), up, dn, bs, ref_pt, mode, maxr,
              cd.use_spikein)
        cache = ws.cache.setdefault(f"chrom_{CU.dsid(ws)}_signal", {})
        if ck not in cache:
            try:
                cache.clear()
                cache[ck] = ui.long_task("Reading signal from the bigWigs", SG.compute_matrix,
                                         {s: cd.bigwigs[s] for s in samples}, regions, int(up), int(dn), int(bs),
                                         ref_pt, mode, 3000, int(maxr), estimate=10)
            except Exception as e:  # noqa: BLE001
                plot_area.warning(f"Could not read the signal: {e}", icon=":material/info:")
                return
        sm = cache[ck]
        if cd.use_spikein and not getattr(sm, "_spiked", False):
            from labseq.core import chromatin as C

            for s_, f in C.signal_scale(cd).items():
                if s_ in sm.values:
                    sm.values[s_] = sm.values[s_] * f
            sm._spiked = True
            st.caption("Signal scaled by spike-in reads (Import page).")
        clusters = SG.kmeans_rows(sm, int(kclu), samples) if kclu and len(sm.regions) > kclu else None
        groups = cd.groups().to_dict()
        title = f"{where}" + (f" ({len(sm.regions):,} of {len(regions):,})" if len(sm.regions) < len(regions) else "")
        with plot_area:
            t1, t2 = st.tabs(["Profile", "Heatmap"])
            with t1:
                ui.figure(ws, f"{k}_prof", CP.profile_plot(sm, samples, clusters, groups, by_group, title),
                          lambda: CP.s_profile_plot(sm, samples, clusters, groups, by_group, title), section=SECTION,
                          title=f"Profile: {title}")
            with t2:
                ui.figure(ws, f"{k}_heat", CP.signal_heatmap(sm, samples, clusters, None, title),
                          lambda: CP.s_signal_heatmap(sm, samples, clusters, None, title), section=SECTION,
                          title=f"Heatmap: {title}",
                          caption="Regions sorted by mean signal (within clusters). Signal = coverage per million "
                                  "fragments as in the bigWigs.")
        if clusters is not None:
            counts = pd.Series(clusters).value_counts().sort_index()
            st.write("**Clusters**: " + ", ".join(f"{i + 1}: {n:,} regions" for i, n in counts.items()))
            c = st.columns([2, 1])
            prefix = c[0].text_input("Save clusters as peak sets named", f"{where} cluster", key=f"{k}_clname")
            if c[1].button("Save clusters", key=f"{k}_clsave", icon=":material/bookmark_add:", width="stretch"):
                for i in sorted(counts.index):
                    CU.save_peak_set(ws, f"{prefix} {i + 1}", sm.regions[clusters == i], f"signal cluster {i + 1}")
                st.toast("Saved. Use them for motifs, GO or overlaps.", icon=":material/bookmark_added:")


MODULE = ChromSignal(
    id="chrom_signal",
    name="Signal plots",
    category="Annotation & signal",
    description="Profile plots and heatmaps of bigWig signal around TSSs, gene bodies or peak sets, with k-means.",
    icon=":material/stacked_line_chart:",
    requires=("chrom", "chrom_bigwig"),
    order=50,
    assays=CHROM_ASSAYS,
)
