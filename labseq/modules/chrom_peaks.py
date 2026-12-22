"""Consensus peaks, overlaps between peak sets (UpSet / Venn) and the saved peak sets."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import chromui as CU
from labseq import plots as P
from labseq import static_plots as S
from labseq import ui
from labseq.analysis import compare as CMP
from labseq.analysis import peaks as PK
from labseq.core.registry import CHROM_ASSAYS, Module
from labseq.core.workspace import Workspace

SECTION = "Peaks"
PEAK_COLS = ["chrom", "start", "end", "nearest_gene", "distance_to_tss", "feature", "n_samples", "samples"]


def peak_table(cd, regions: pd.DataFrame | None = None) -> pd.DataFrame:
    r = cd.consensus if regions is None else regions
    t = r[[c for c in PEAK_COLS if c in r.columns]].copy()
    if cd.counts is not None:
        common = [i for i in t.index if i in cd.counts.index]
        if common:
            cpm = cd.counts / cd.counts.sum() * 1e6
            t.loc[common, "mean CPM"] = cpm.loc[common].mean(axis=1).round(2)
    return t


class ChromPeaks(Module):
    def render(self, ws: Workspace) -> None:
        st.title(f"Peaks and overlaps: {CU.assay_name(ws)}")
        cd = CU.needs(ws, self)
        if cd is None:
            return
        names = ["Consensus peaks", "Overlaps (UpSet / Venn)", "Peak sets"]
        tabs = dict(zip(names, ui.tabs(names), strict=True))
        with tabs["Consensus peaks"], ui.guarded("Consensus peaks"):
            self._consensus(ws, cd)
        with tabs["Overlaps (UpSet / Venn)"], ui.guarded("Overlaps (UpSet / Venn)"):
            self._overlaps(ws, cd)
        with tabs["Peak sets"], ui.guarded("Peak sets"):
            self._sets(ws, cd)

    def _consensus(self, ws, cd) -> None:
        if cd.consensus is None:
            ui.note("No consensus peaks yet: add peak files or a consensus count table on the Import page.")
            return
        st.caption(CU.HELP["consensus"])
        t = peak_table(cd)
        k = CU.key(ws, "cons_tbl")
        picked = ui.gene_table(t, k, title=f"{len(t):,} consensus peaks", search_cols=("nearest_gene", "chrom"),
                               show_label="Pick peaks", what="peaks", download_name=f"{ws.assay} consensus peaks")
        CU.browser_buttons(cd, picked, k)
        if picked:
            CU.save_set_button(ws, cd.consensus.loc[picked], "Picked peaks", k, "picked")
        c = st.columns(2)
        c[0].download_button("Consensus peaks as BED", PK.regions_to_bed(cd.consensus, "nearest_gene"
                                                                        if "nearest_gene" in cd.consensus else None),
                             file_name=f"{ws.assay}_consensus_peaks.bed", key=CU.key(ws, "cons_bed"),
                             icon=":material/download:")
        if cd.peaks and "groups" in cd.consensus.columns:
            st.markdown("**Save each group's peaks** (consensus peaks found in its replicates)")
            c = st.columns([2, 1])
            reps = c[0].number_input("Found in at least this many replicates", 1, 10, 1, key=CU.key(ws, "grp_reps"))
            if c[1].button("Save group peak sets", key=CU.key(ws, "grp_save"), icon=":material/bookmark_add:"):
                sets = PK.group_peak_sets(cd.consensus, cd.peaks, cd.groups(), int(reps))
                for g, ids in sets.items():
                    CU.save_peak_set(ws, f"{g} peaks", cd.consensus.loc[sorted(ids)], f"group {g}")
                st.toast(f"Saved {len(sets)} group peak sets.", icon=":material/bookmark_added:")

    def _overlaps(self, ws, cd) -> None:
        sets_all = CU.peak_sets(ws, include_all=False)
        if len(sets_all) < 2:
            st.info("Overlaps need at least two peak sets: load peak files (one per sample) or save peak sets.",
                    icon=":material/info:")
            return
        groups = cd.groups()
        mode = st.radio("Compare", ["Groups (replicate-supported peaks)", "Peak sets I choose"], horizontal=True,
                        key=CU.key(ws, "ov_mode"))
        if mode.startswith("Groups"):
            if not cd.peaks or cd.consensus is None:
                ui.note("This plot compares the peaks of each sample, and only a combined table is loaded: add the peak file of each sample on the Import page.")
                return
            reps = st.number_input("Found in at least this many replicates", 1, 10, 1, key=CU.key(ws, "ov_reps"))
            idsets = PK.group_peak_sets(cd.consensus, cd.peaks, groups, int(reps))
            regions = cd.consensus
        else:
            chosen = CU.peak_set_picker(ws, CU.key(ws, "ov_sets"), "Peak sets", multi=True,
                                        default=list(sets_all)[:3])
            if len(chosen) < 2:
                st.info("Pick at least two peak sets.", icon=":material/info:")
                return
            union = pd.concat([r[["chrom", "start", "end"]] for r in chosen.values()], ignore_index=True)
            regions = PK.merge_regions(union)[["chrom", "start", "end"]]
            regions.index = [f"region_{i + 1}" for i in range(len(regions))]
            idsets = {n: set(regions.index[PK.overlaps(regions, r)]) for n, r in chosen.items()}
            st.caption(f"Peaks of the chosen sets merged into {len(regions):,} regions; a region counts for a set "
                       "when one of the set's peaks overlaps it.")
        idsets = {k_: v for k_, v in idsets.items() if v}
        if len(idsets) < 2:
            st.info("At most one of these sets has regions, so there is nothing to compare. Pick other sets or loosen the settings.", icon=":material/info:")
            return
        k = CU.key(ws, "ov")
        inter = ui.upset_controls(f"{k}_up", CMP.intersections(idsets, 1, 500))
        sizes = {k_: len(v) for k_, v in idsets.items()}
        if inter.empty:
            st.info("No regions are left with these settings: lower the minimum number of samples or pick other sets.", icon=":material/info:")
            return
        ev = ui.figure(ws, f"{k}_upset", P.upset(inter, sizes, "Peak overlaps (UpSet)", "regions"),
                       lambda: S.upset(inter, sizes, "Peak overlaps (UpSet)", "regions"), section=SECTION,
                       title="Peak overlaps (UpSet)", select=True)
        if 2 <= len(idsets) <= 3:
            vc = CMP.venn_counts(idsets)
            names = list(idsets)
            ui.figure(ws, f"{k}_venn", P.venn(vc, names, "Peak overlaps (Venn)"),
                      lambda: S.venn(vc, names, "Peak overlaps (Venn)"), section=SECTION, title="Peak overlaps (Venn)")
        st.markdown("**Save an intersection as a peak set**")
        labels = list(inter["label"])
        pts = []
        try:
            pts = [p["x"] for p in ev.selection.points] if ev is not None else []
        except AttributeError:
            pts = []
        default = labels[int(pts[0])] if pts and int(pts[0]) < len(labels) else labels[0]
        c = st.columns([3, 1])
        lab = c[0].selectbox("Intersection (or click a bar)", labels, index=labels.index(default),
                             key=CU.key(ws, "ov_pick"))
        ids = inter.loc[inter["label"] == lab, "genes"].iloc[0]
        c[1].metric("Regions", f"{len(ids):,}")
        only = [n for n in idsets if n in lab.split(" & ")]
        name = (" & ".join(only) + " only") if len(only) < len(idsets) else "In all sets"
        CU.save_set_button(ws, regions.loc[ids], name, f"{k}_save", f"overlap {lab}")

    def _sets(self, ws, cd) -> None:
        saved = CU.store(ws, "peaksets")
        if not saved:
            ui.note("No saved peak sets yet. Save them from differential peaks (gained / lost), overlaps, signal "
                    "clusters or any peak table.")
        else:
            rows = [{"Peak set": n, "Regions": len(p.regions), "From": p.source,
                     "Saved": f"{p.created:%Y-%m-%d %H:%M}"} for n, p in saved.items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            c = st.columns([3, 1, 1])
            pick = c[0].selectbox("Peak set", list(saved), key=CU.key(ws, "ps_pick"))
            ps = saved[pick]
            c[1].download_button("BED", PK.regions_to_bed(ps.regions, "nearest_gene" if "nearest_gene" in
                                                          ps.regions else None),
                                 file_name=f"{ui.slug(pick)}.bed", key=CU.key(ws, "ps_bed"),
                                 icon=":material/download:", width="stretch")
            if c[2].button("Delete", key=CU.key(ws, "ps_del"), icon=":material/delete:", width="stretch"):
                del saved[pick]
                st.rerun()
            st.dataframe(peak_table(cd, ps.regions) if {"chrom", "start", "end"} <= set(ps.regions.columns)
                         else ps.regions, height=260, width="stretch")
        st.markdown("**Combine peak sets**")
        sets = CU.peak_sets(ws)
        if len(sets) < 2:
            return
        c = st.columns([2, 2, 1])
        a = c[0].selectbox("First", list(sets), key=CU.key(ws, "ps_a"))
        b = c[1].selectbox("Second", [n for n in sets if n != a], key=CU.key(ws, "ps_b"))
        op = c[2].selectbox("Keep", ["Overlapping", "Only in first"], key=CU.key(ws, "ps_op"))
        ra, rb = sets[a], sets[b]
        hit = PK.overlaps(ra, rb)
        res = ra[hit] if op == "Overlapping" else ra[~hit]
        st.caption(f"{len(res):,} of {len(ra):,} regions of '{a}'.")
        CU.save_set_button(ws, res, f"{a} {'and' if op == 'Overlapping' else 'not'} {b}", CU.key(ws, "ps_comb"),
                           f"combine {a} {op} {b}")
        bed = st.file_uploader("Add a peak set from a BED file", type=["bed", "narrowPeak", "broadPeak", "gz"],
                               key=CU.key(ws, "ps_up"))
        if bed is not None and st.button("Add", key=CU.key(ws, "ps_up_go")):
            from labseq.core.chromatin import read_peaks

            p, _ = read_peaks(bed.getvalue(), bed.name)
            p.index = PK.peak_label(p)
            CU.save_peak_set(ws, bed.name.rsplit(".", 1)[0], p, f"file {bed.name}")
            st.rerun()


MODULE = ChromPeaks(
    id="chrom_peaks",
    name="Peaks & overlaps",
    category="Peaks",
    description="Consensus peak table, UpSet / Venn overlaps of groups or peak sets, saving and combining peak sets.",
    icon=":material/join:",
    requires=("chrom",),
    order=20,
    assays=CHROM_ASSAYS,
)
