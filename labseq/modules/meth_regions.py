"""Methylation by region type (promoters, CpG islands, shores, gene bodies, enhancers / peaks, BED) and profiles
across genes and peaks (metaplots)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from labseq import meth_plots as MP
from labseq import ui
from labseq.analysis import methylation as MA
from labseq.core import methylation as ME
from labseq.core.registry import Module
from labseq.core.workspace import Workspace
from labseq.modules import meth_diff as MD
from labseq.modules import meth_import as MI

SECTION = "Methylation by region"


def _mark_pick(md: ME.MethData, key: str, multi: bool = False):
    marks = md.marks()
    if multi:
        return st.multiselect("Marks", marks, default=marks, format_func=ME.MARK_SHORT.get, key=key)
    return st.radio("Mark", marks, format_func=ME.MARK_SHORT.get, horizontal=True, key=key) if len(marks) > 1 \
        else marks[0]


class MethRegions(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Methylation by region and profiles")
        md = MI.needs(ws)
        if md is None:
            return
        names = ["Region types", "Profiles across genes and peaks", "Profile heatmaps", "Islands, shores & shelves",
                 "CpG density & promoter classes"]
        tabs = ui.tabs(names, key="mreg_tabs")
        with tabs[0], ui.guarded("Region types"):
            self._summary(ws, md)
        with tabs[1], ui.guarded("Profiles"):
            self._profiles(ws, md)
        with tabs[2], ui.guarded("Profile heatmaps"):
            self._heatmaps(ws, md)
        with tabs[3], ui.guarded("Islands, shores & shelves"):
            self._landscape(ws, md)
        with tabs[4], ui.guarded("CpG density & promoter classes"):
            self._classes(ws, md)

    def _summary(self, ws, md: ME.MethData) -> None:
        choices = MD.region_choices(ws, md)
        default = [k for k in ("promoters", "cgi", "shores", "bodies") if k in choices and
                   (md.genes is not None or k not in ("promoters", "bodies"))]
        c = st.columns([3, 2, 1])
        kinds = c[0].multiselect("Region types", list(choices), default=default, format_func=choices.get,
                                 key="mreg_kinds")
        with c[1]:
            mark = _mark_pick(md, "mreg_mark")
        min_cov = c[2].number_input("Reads at least", 1, 100, 5, key="mreg_cov")
        MD.bed_adder(md, "mreg")
        if not kinds:
            return
        levels, notes = {}, []
        for k in kinds:
            try:
                reg = MD.get_regions(ws, md, k)
            except Exception as e:  # noqa: BLE001
                notes.append(f"{choices[k]}: {e}")
                continue
            lev = MA.region_levels(md, reg, mark, int(min_cov), 1)
            n = int(lev.notna().any(axis=1).sum())
            notes.append(f"{choices[k].split(' (')[0]}: {n:,} of {len(reg):,} regions with ≥ {min_cov} reads")
            if n:
                levels[choices[k].split(" (")[0]] = lev
        if not levels:
            ui.problem("None of these region types has enough coverage.", what="No data")
            return
        groups = md.samples["group"].astype(str)
        ui.figure(ws, f"mreg_box_{mark}", MP.region_boxes(levels, groups, f"{ME.MARK_SHORT[mark]} by region type"),
                  lambda: MP.s_region_boxes(levels, groups, f"{ME.MARK_SHORT[mark]} by region type"),
                  section=SECTION, title=f"{ME.MARK_SHORT[mark]} by region type",
                  caption="Each box: regions of that type, mean of the replicates of each group. CpG islands and "
                          "active promoters are usually unmethylated, gene bodies of expressed genes methylated.")
        st.caption(" · ".join(notes))
        rows = []
        for name, lev in levels.items():
            for g in groups.unique():
                cols = [s for s in lev.columns if groups.get(s) == g]
                v = lev[cols].mean(axis=1).dropna()
                rows.append({"regions": name, "group": g, "median %": round(float(v.median()), 1) if len(v) else None,
                             "mean %": round(float(v.mean()), 1) if len(v) else None, "regions with data": len(v)})
        tab = pd.DataFrame(rows)
        st.dataframe(tab, hide_index=True, width="stretch")
        ui.table_download(tab, "methylation by region", "mreg_tbl")

    @staticmethod
    def _region_options(ws, md: ME.MethData) -> dict[str, str]:
        opts = {}
        if md.genes is not None:
            opts["genes"] = "Gene bodies (TSS → TES, scaled)"
        opts.update({k: v for k, v in MD.region_choices(ws, md).items() if k not in ("bodies", "tiles")})
        for n in ws.store(ws.chrom_kind("peaksets")):
            opts[f"set:{n}"] = f"Saved regions: {n}"
        return opts

    @staticmethod
    def _regions(ws, md: ME.MethData, what: str, cap: int = 20000):
        strand = None
        if what == "genes":
            g = md.genes.genes
            if (g["biotype"] == "protein_coding").any():
                g = g[g["biotype"] == "protein_coding"]
            g = g[g["chrom"].isin(set(md.cpg["chrom"].astype(str)))]
            reg = g[["chrom", "start", "end", "gene_name"]]
            strand = g["strand"]
        elif what.startswith("set:"):
            reg = ws.store(ws.chrom_kind("peaksets"))[what[4:]].regions
        else:
            reg = MD.get_regions(ws, md, what)
        if len(reg) > cap:
            reg = reg.sample(cap, random_state=0)
            st.caption(f"{cap:,} regions drawn at random from the set.")
        return reg, strand

    def _profiles(self, ws, md: ME.MethData) -> None:
        opts = self._region_options(ws, md)
        c = st.columns([3, 2, 1, 1])
        what = c[0].selectbox("Regions", list(opts), format_func=opts.get, key="mreg_prof_what")
        with c[1]:
            marks = _mark_pick(md, "mreg_prof_marks", multi=True)
        flank = c[2].number_input("Flanks (bp)", 500, 20000, 2000, 500, key="mreg_prof_flank")
        scaled_default = what in ("genes", "cgi")
        scaled = c[3].toggle("Scaled", scaled_default, key=f"mreg_prof_scaled_{what}",
                             help="Scale each region from start to end (genes, islands); off: around the centres "
                                  "(peaks, DMRs).")
        if not marks:
            return
        reg, strand = self._regions(ws, md, what)
        if not len(reg):
            ui.problem("This region set is empty.")
            return
        parts = []
        for m in marks:
            ck = f"chrom_{ws.dataset_id()}_meta_{what}_{m}_{flank}_{scaled}_{len(reg)}"
            if ck not in ws.cache:
                ws.cache[ck] = ui.long_task(f"Profile of {ME.MARK_SHORT[m]}", MA.metaplot, md, reg, m, scaled,
                                            int(flank), 40, 3, strand, estimate=5)
            mp = ws.cache[ck].copy()
            mp["series"] = mp["group"] + (f" {ME.MARK_SHORT[m]}" if len(marks) > 1 else "")
            mp["dash"] = {"total": None, "5mC": "dash", "5hmC": "dot"}.get(m)
            parts.append(mp)
        mp = pd.concat(parts, ignore_index=True)
        lab = opts[what].split(" (")[0]
        se = ("TSS", "TES") if what == "genes" else ("start", "end")
        ui.figure(ws, f"mreg_meta_{ui.slug(what)}", MP.metaplot(mp, scaled, f"Methylation across {lab}",
                                                               start=se[0], end=se[1]),
                  lambda: MP.s_metaplot(mp, scaled, f"Methylation across {lab}", start=se[0], end=se[1]),
                  section=SECTION, title=f"Methylation across {lab}",
                  caption=f"{len(reg):,} regions; reads of each group pooled per bin. Solid: 5mC + 5hmC, dashed: "
                          "5mC, dotted: 5hmC.")


    def _heatmaps(self, ws, md: ME.MethData) -> None:
        opts = self._region_options(ws, md)
        c = st.columns([3, 2, 1, 1])
        what = c[0].selectbox("Regions", list(opts), format_func=opts.get, key="mreg_hm_what")
        with c[1]:
            mark = _mark_pick(md, "mreg_hm_mark")
        flank = c[2].number_input("Flanks (bp)", 500, 20000, 2000, 500, key="mreg_hm_flank")
        scaled = c[3].toggle("Scaled", what in ("genes", "cgi"), key=f"mreg_hm_scaled_{what}")
        groups = list(dict.fromkeys(md.samples["group"].astype(str)))
        c = st.columns([2, 2, 1])
        sort = c[0].selectbox("Sort regions by", ["mean", "delta", "position"], key="mreg_hm_sort",
                              format_func={"mean": "Methylation (high to low)", "delta": "Change between groups",
                                           "position": "Position"}.get)
        by = c[1].selectbox("Methylation of", ["all groups", *groups], key="mreg_hm_by", disabled=sort != "mean")
        n = c[2].number_input("Regions at most", 100, 5000, 1500, 100, key="mreg_hm_n")
        reg, strand = self._regions(ws, md, what, int(n))
        if not len(reg):
            ui.problem("This region set is empty.")
            return
        ck = f"chrom_{ws.dataset_id()}_pmat_{what}_{mark}_{flank}_{scaled}_{len(reg)}"
        if ck not in ws.cache:
            ws.cache[ck] = ui.long_task("Profile heatmap", MA.profile_matrix, md, reg, mark, scaled, int(flank), 40,
                                        1, strand, estimate=8)
        mats = ws.cache[ck]
        order = MA.order_rows(mats, sort, None if by == "all groups" else by)
        mats = {g: m.loc[order] for g, m in mats.items()}
        lab = opts[what].split(" (")[0]
        se = ("TSS", "TES") if what == "genes" else ("start", "end")
        mode = st.radio("Show", ["Each group", "Mean of the groups"], horizontal=True, key="mreg_hm_mode")
        if mode.startswith("Mean"):
            mats = {"mean of the groups": sum(m.fillna(m.mean().mean()) for m in mats.values()) / len(mats)}
        ui.figure(ws, f"mreg_hm_{ui.slug(what)}", MP.profile_heatmap(mats, scaled, f"{ME.MARK_SHORT[mark]} across {lab}",
                                                                    se[0], se[1]),
                  lambda: MP.s_profile_heatmap(mats, scaled, f"{ME.MARK_SHORT[mark]} across {lab}", se[0], se[1]),
                  section=SECTION, title=f"Profile heatmap: {lab}",
                  caption=f"{len(order):,} regions (rows, same order in every panel); 40 bins along each region "
                          "and its flanks; reads of each group pooled. Blue unmethylated, red methylated.")

    def _landscape(self, ws, md: ME.MethData) -> None:
        mark = _mark_pick(md, "mreg_land_mark")
        min_cov = st.number_input("Reads at least", 1, 100, 5, key="mreg_land_cov")
        kinds = {"cgi": "CpG islands", "shores": "Shores (≤ 2 kb)", "shelves": "Shelves (2-4 kb)",
                 "tiles": "Open sea (1 kb windows)"}
        levels = {}
        for k, lab in kinds.items():
            reg = ME.build_regions(md, k)
            if k == "tiles":  # windows away from islands, shores and shelves
                near = pd.concat([ME.build_regions(md, x) for x in ("cgi", "shores", "shelves")])
                reg = reg[~MA.overlaps_any(reg, near)]
            lev = MA.region_levels(md, reg, mark, int(min_cov), 1)
            if lev.notna().any().any():
                levels[lab] = lev
        if not levels:
            ui.problem("No region of these types has enough coverage.", what="No data")
            return
        groups = md.samples["group"].astype(str)
        ui.figure(ws, f"mreg_land_{mark}", MP.region_boxes(levels, groups, "From CpG islands to the open sea"),
                  lambda: MP.s_region_boxes(levels, groups, "From CpG islands to the open sea"), section=SECTION,
                  title="CpG islands, shores, shelves, open sea",
                  caption="Islands are found from CpG density in the data (≥ 7 CpGs per 100 bp over ≥ 300 bp). "
                          "Methylation usually rises from islands to the open sea; changes in shores often track "
                          "gene expression (Irizarry et al. 2009).")

    def _classes(self, ws, md: ME.MethData) -> None:
        from labseq.analysis import methtools as T

        mark = _mark_pick(md, "mreg_cls_mark")
        c = st.columns(2)
        with c[0]:
            d = T.density_vs_meth(md, mark)
            ui.figure(ws, f"mreg_dens_{mark}", MP.density2d(d, "density", "meth", "CpG density and methylation",
                                                            "CpGs per 100 bp (1 kb windows)", "% methylation"),
                      lambda: MP.s_density2d(d, "density", "meth", "CpG density and methylation",
                                             "CpGs per 100 bp", "% methylation"), section=SECTION,
                      title="CpG density vs methylation",
                      caption="CpG-poor DNA is mostly methylated; CpG-rich windows (islands) mostly unmethylated.")
        if md.genes is None:
            with c[1]:
                ui.problem("Promoter classes need gene models (choose the genome or a GTF on the Import page).",
                           what="No gene models")
            return
        src = MD.sequences(md)
        pc, how = T.promoter_classes(md, src, mark)
        gcols = [x for x in pc.columns if x.startswith("% ")]
        with c[1]:
            levels = {k: pc.loc[pc["cls"] == k, gcols].rename(columns=lambda x: x[2:]) for k in ("HCP", "ICP", "LCP")
                      if (pc["cls"] == k).any()}
            groups = pd.Series({g[2:]: g[2:] for g in gcols})
            ui.figure(ws, f"mreg_pcls_{mark}", MP.region_boxes(levels, groups, "Methylation by promoter class"),
                      lambda: MP.s_region_boxes(levels, groups, "Methylation by promoter class"), section=SECTION,
                      title="Promoter classes",
                      caption="HCP: high-CpG promoters (CpG o/e > 0.75, GC > 55 %), ICP: intermediate, LCP: low "
                              "(o/e < 0.48), after Weber et al. 2007. HCPs stay unmethylated even when silent; LCPs "
                              "are methylated unless active.")
        d2 = pc.assign(meth=pc[gcols].mean(axis=1)).dropna(subset=["meth"])
        ui.figure(ws, f"mreg_oe_{mark}", MP.xy_scatter(d2, "cpg_oe", "meth", "cls", "CpG o/e and methylation of "
                                                      "promoters", "CpG observed / expected (TSS −700 to +500)",
                                                      "% methylation (mean of groups)", "gene_name", vlines=(0.48, 0.75)),
                  lambda: MP.s_xy_scatter(d2, "cpg_oe", "meth", "cls", "CpG o/e and methylation of promoters",
                                          "CpG observed / expected", "% methylation", "gene_name",
                                          vlines=(0.48, 0.75)),
                  section=SECTION, title="Promoter CpG o/e vs methylation")
        st.caption(("CpG o/e and GC from the genome sequence." if how == "sequence" else
                    ":orange[●] No genome sequence: CpG o/e estimated from the CpGs in the data with a mouse-average "
                    "GC of 42 %; add the genome FASTA on the Import page for exact classes.")
                   + f" {len(pc):,} promoters: " + ", ".join(f"{k} {int((pc['cls'] == k).sum()):,}"
                                                            for k in ("HCP", "ICP", "LCP")))
        ui.table_download(pc, "promoter classes", "mreg_pcls_tbl")


MODULE = MethRegions(
    id="meth_regions",
    name="Regions & profiles",
    category="Annotation & signal",
    description="Methylation of promoters, CpG islands, shores, gene bodies, peaks or your BED per group; "
                "metaplots across genes, islands and peaks.",
    icon=":material/stacked_line_chart:",
    requires=("meth",),
    order=30,
    assays=("meth",),
)
