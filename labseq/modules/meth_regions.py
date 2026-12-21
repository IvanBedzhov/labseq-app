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
        t1, t2 = ui.tabs(["Region types", "Profiles across genes and peaks"], key="mreg_tabs")
        with t1, ui.guarded("Region types"):
            self._summary(ws, md)
        with t2, ui.guarded("Profiles"):
            self._profiles(ws, md)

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

    def _profiles(self, ws, md: ME.MethData) -> None:
        opts = {}
        if md.genes is not None:
            opts["genes"] = "Gene bodies (TSS → TES, scaled)"
        opts.update({k: v for k, v in MD.region_choices(ws, md).items() if k not in ("bodies", "tiles")})
        for n in ws.store(ws.chrom_kind("peaksets")):
            opts[f"set:{n}"] = f"Saved regions: {n}"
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
        strand = None
        if what == "genes":
            g = md.genes.genes
            if (g["biotype"] == "protein_coding").any():
                g = g[g["biotype"] == "protein_coding"]
            g = g[g["chrom"].isin(set(md.cpg["chrom"].astype(str)))]
            reg = g[["chrom", "start", "end"]]
            strand = g["strand"]
        elif what.startswith("set:"):
            reg = ws.store(ws.chrom_kind("peaksets"))[what[4:]].regions
        else:
            reg = MD.get_regions(ws, md, what)
        if not len(reg):
            ui.problem("This region set is empty.")
            return
        if len(reg) > 20000:
            reg = reg.sample(20000, random_state=0)
            st.caption("20,000 regions drawn at random from the set.")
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
